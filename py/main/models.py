import pandas as pd
import numpy as np
import utils
import ast # for parsing stringified lists
from pyBKT.models import Model as BKTBase


PATH = 'Masterarbeit/Masterarbeit/data/student_kes.csv'
class Model:

    def prep(self):
        '''
        do the preparation work needed to perform a prediction
        '''
        pass
    def predict(self, present) -> pd.DataFrame:
        '''
        return some prediciton based on the provided present
        '''
        pass

class JaccardModel(Model):
    def __init__(self, lenOfDataset):
        self.len = lenOfDataset
        self.df = None

    def prep(self):
        
        prep = utils.DataPrepper(PATH)
        self.df = prep.get_jaccard_matrix()
        
    def predict(self, present) -> pd.DataFrame:
        all_tasks = self.df.columns.tolist()

        if present.shape[1] == 0:
            # No known data yet — return neutral prediction
            return pd.DataFrame([[0.5] * len(all_tasks)], columns=all_tasks)

        known_tasks = present.columns
        known_values = present.iloc[0]

        predictions = []
        for target in all_tasks:
            if target in known_tasks:
                pred = known_values[target]
            else:
                # Weighted average using Jaccard similarities
                # We expect a high Jaccard stands for high regression
                sims = self.df.loc[known_tasks, target]
                weights = sims.values
                values = known_values.values
                numer = np.dot(weights, values)
                denom = np.sum(weights)
                pred = numer / denom if denom > 0 else 0.5
            predictions.append(pred)

        return pd.DataFrame([predictions], columns=all_tasks)

class newJaccardModel(Model):
    def __init__(self, lenOfDataset):
        self.len = lenOfDataset
        self.df = None

    def prep(self):
        
        prep = utils.DataPrepper(PATH)
        self.df = prep.get_jaccard_matrix()
        self.task2KEs = prep.get_task2KE_map()
        
    def predict(self, present) -> pd.DataFrame:
        all_tasks = self.df.columns.tolist()

        if present.shape[1] == 0:
            # No known data yet — return neutral prediction
            return pd.DataFrame([[0.5] * len(all_tasks)], columns=all_tasks)

        known_tasks = present.columns
        known_values = present.iloc[0]


        ke_scores = {}
        ke_counts = {}

        # count the occurences
        for t, val in zip(known_tasks, known_values):
            for ke in self.task2KEs[t]:
                ke_scores.setdefault(ke, []).append(val)
                ke_counts[ke] = ke_counts.get(ke, 0) + 1

        # Aggregate student knowledge per KE
        ke_mastery = {ke: np.mean(vals) for ke, vals in ke_scores.items()}
        ke_exposures = ke_counts  # how often each KE was shown


        predictions = []
        for target in all_tasks:
            # most simple case: the target task is already solved
            if target in known_tasks:
                pred = known_values[target]
            else:
                # Weighted average using Jaccard similarities
                # We expect a high Jaccard stands for high regression
                sims = self.df.loc[known_tasks, target]
                weights = sims.values
                values = known_values.values

                # This is the vanilla prediction
                numer = np.dot(weights, values)
                denom = np.sum(weights)
                base_pred = numer / denom if denom > 0 else 0.5

                # Adjust with KE knowledge confidence
                target_kes = self.task2KEs[target]
                ke_contribs = []
                for ke in target_kes: # iterate over each KE needed for target
                    if ke in ke_mastery: # If KE hasnt been seen, skip it

                        # Confidence weighting (more exposures -> more reliable)
                        exposure = ke_exposures[ke]
                        confidence = exposure / (exposure + 2)  # Laplace-style smoothing

                        # blend students mastery of KE with neutral baseline
                        ke_contribs.append(confidence * ke_mastery[ke] + (1-confidence) * 0.5)

                if ke_contribs:
                    ke_adjusted = np.mean(ke_contribs)
                    pred = (0.5 * base_pred + 0.5 * ke_adjusted)  # blend Jaccard & KE signal
                else:
                    pred = base_pred

            predictions.append(pred)

        return pd.DataFrame([predictions], columns=all_tasks)

class KE_Tracing(Model):
    def __init__(self, lenOfDataset):
        self.len = lenOfDataset
        self.df = None

    def prep(self):
        
        prep = utils.DataPrepper(PATH)
        self.df = prep.get_jaccard_matrix()

class MLR(Model):
    def __init__(self, lenOfDataset, reCompute = False ):
        self.reCompute = reCompute
        self.len = lenOfDataset
        self.df = None
        self.all_tasks = None

    def _compute_mlr(self):
        dp = utils.DataPrepper(PATH)
        df = dp.get_scores('Score')
        
        stat = utils.StatisticHelper(df)
        r2_df = stat.computeMultipleRegression()
        self.df = r2_df.sort_values(by="r_squared", ascending = False)
        self.df.to_csv('out.csv')
        print("\nTop 10 predictive task combinations:")
        print(self.df.head(10))

    def _load_mlr(self):
        self.df = pd.read_csv('mlr_table.csv')

    def prep(self):
        if self.reCompute:
            self._compute_mlr()
        else:
            self._load_mlr()
        self.df['predictors'] = self.df['predictors'].apply(ast.literal_eval)
        self.all_tasks = sorted(set(self.df['target']) |
                                set(np.concatenate(self.df['predictors'].values)))


    def predict(self, present: pd.DataFrame):
        # print(present)
        known_tasks = set(present.columns)
        known_values = present.iloc[0]
        predictions = {}

        for _, row in self.df.iterrows():
            target = row['target']
            predictors = row['predictors']
            r_squared = row['r_squared']

            # Check if we know any of the predictors
            usable_preds = [p for p in predictors if p in known_tasks]
            if not usable_preds:
                predictions[target] = 2.5  # or known_values.mean(), or global mean
                continue

            values = [known_values[p] for p in usable_preds]
            # pred_value = np.mean(values)  # Can be weighted mean if needed
            pred_value = np.average(values, weights=[r_squared]*len(values))
            predictions[target] = pred_value

        # Fill in any tasks not in the regression table
        for task in self.all_tasks:
            if task not in predictions:
                predictions[task] = known_values.get(task, 2.5)  # Use actual if known, else default

        return pd.DataFrame([ [predictions[task] for task in self.all_tasks] ], columns=self.all_tasks)

class BKT(Model):
    def __init__(self, skill_name='default_skill'):
        self.model = BKTBase()
        self.skill = skill_name

    def prep(self, df):
        """
        df: a DataFrame with columns ['student_id', 'task_id', 'correct'] where:
        - task_id is mapped to a 'skill' (here we assume one skill for simplicity)
        - correct is 0 or 1
        """
        bkt_data = df.copy()
        bkt_data['skill_name'] = self.skill
        bkt_data = bkt_data.rename(columns={
            'student_id': 'user_id',
            'task_id': 'problem_id',
            'correct': 'correct'
        })
        self.model.fit(data=bkt_data, skills=[self.skill])

    def predict(self, present: pd.DataFrame) -> pd.DataFrame:
        """Returns probabilities of success on future tasks (between 0 and 1)"""
        num_tasks = present.shape[1]
        known = present.values[0, :].astype(float)
        known_bin = (known >= 2.5).astype(int)  # threshold: 2.5 for "correct"

        state = self.model.predict(data={
            'user_id': [0]*len(known_bin),
            'problem_id': list(range(len(known_bin))),
            'correct': known_bin,
            'skill_name': [self.skill]*len(known_bin)
        })

        p_correct = state['correct_predictions']
        avg_score = p_correct * 5.0  # scale to 0–5 as in your dataset

        full = np.zeros((1, num_tasks))
        full[0, len(known_bin):] = avg_score[len(known_bin):]
        return pd.DataFrame(full, columns=present.columns)

if __name__ == "__main__":
    jcm = JaccardModel(10)
    jcm.prep()
    # print(jcm.predict())