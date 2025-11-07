'''
This is a collection of the different models used in the thesis paper. Note, that BKT and DKT are not used here as they require some special sauce™ to get working. All the calling and prep work for DKT/BKT is handled in the respecting files.
'''

import pandas as pd
import numpy as np
import utils
import ast # for parsing stringified lists
from pyBKT.models import Model as BKTBase


PATH = 'Masterarbeit/data/student_kes.csv'
# PATH_ASSISTMENT = 'Masterarbeit/data/skill_builder_data_corrected_collapsed.csv'
# PATH_ASSISTMENT = 'Masterarbeit/data/non_skill_builder_data_new.csv'
class Model:
    '''
    Baseline parent class to aid as an interface. Every Model should have a prep() and a predict() to make implementation
    inside the simulation easier
    '''
    def prep(self):
        '''
        do the preparation work needed to perform a prediction. Only gets called once
        '''
        pass
    def predict(self, present) -> pd.DataFrame:
        '''
        return some prediciton based on the provided present. Gets called once for each task.
        '''
        pass

class JaccardModel(Model):
    '''
    This is the baseline-Jaccard model that uses jaccard index to generate predictions. Note, how this version was
    ported into the newJaccardModel for easier comparison
    '''
    def __init__(self, lenOfDataset):
        self.len = lenOfDataset
        self.df = None

    def prep(self):
        
        prep = utils.DataPrepper(PATH)
        # prep = utils.DataPrepper(PATH_ASSISTMENT, assistment = True)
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
    '''
    The new version of the Jaccard Model. Tracks exposures to certain KEs and how well they were showen in the past (mastery).
    This implements the baseline-version as well as the extended version and blends them together.
    '''
    def __init__(self, lenOfDataset, blendingRatio = 0.5):
        self.len = lenOfDataset
        self.blendingRatio = blendingRatio
        self.df = None

    def prep(self):
        
        prep = utils.DataPrepper(PATH)
        # prep = utils.DataPrepper(PATH_ASSISTMENT, assistment = True)
        self.df = prep.get_jaccard_matrix()
        self.task2KEs = prep.get_task2KE_map()

    def collapse_scores(self, d, neutral=0.5):
        """Turn a KE-score dict into a single number, handling NaNs safely."""
        if not d:
            return neutral
        vals = [v for v in d.values() if pd.notna(v)]
        if not vals:  # all NaNs
            return neutral
        return float(np.mean(vals))
        
    def predict(self, present, currentTaskName, ) -> pd.DataFrame:
        all_tasks = self.df.columns.tolist()

        if present.shape[1] == 0:
            # No known data yet — return neutral prediction
            return pd.DataFrame([0.5])# pd.DataFrame([[0.5] * len(all_tasks)], columns=all_tasks)

        known_tasks = present.columns
        known_values = present.iloc[0] #known_values are now dicts with KE-Scores per task

        # print(present)

        ke_scores = {}
        ke_counts = {}

        # go over each task and given score
        for t, val_dict in zip(known_tasks, known_values):
            # take the score of the task and add it to the corresponding KEs
            for ke in self.task2KEs[t]:
                if ke in val_dict:
                    score = val_dict[ke]
                    if np.isnan(score):
                        raise ArithmeticError(f'KE Mastery of {ke} has a corrupt score of {score}')
                    ke_scores.setdefault(ke, []).append(score)
                    ke_counts[ke] = ke_counts.get(ke, 0) + 1    # this counts the occurences of the KEs

        # Give each KE the mean value for the mastery
        ke_mastery = {ke: np.nanmean(vals) for ke, vals in ke_scores.items()}

        # how often each KE was shown, chances of actually performing good
        ke_exposures = ke_counts 


        predictions = []
        # for target in all_tasks:
        target = currentTaskName
        # most simple case: the target task is already solved
        if target in known_tasks:
            # sum up the whole dictionary to one single score
            pred = self.collapse_scores(known_values[target])
            # print(f"[{target}] already solved → prediction = {pred:.3f}")
            # pred = np.mean(list(known_values[target].values()))
        else:
            # Weighted average using Jaccard similarities. Averages the score of one task and uses it to compute
            # the prediciton
                    
            # get the Jaccards from the target task to every other task. Skip already known tasks
            sims = self.df.loc[known_tasks, target]
            weights = sims.values # these are the raw jaccard indices
            
            # this averages the achieved score on each task (over each provided KE)
            values = [self.collapse_scores(d) for d in known_values.values]

            # compute the weighted sum of all values using the dot-product of weight vec and value vec
            numer = np.dot(weights, values) 
            denom = np.sum(weights)         
            base_pred = numer / denom if denom > 0 else 0.5 # if every weight is 0, default to .5
            # print(f"\n[{target}] BASE PREDICTION")
            # print(f"  sims (weights): {weights}")
            # print(f"  values:        {values}")
            # print(f"  numerator:     {numer:.3f}")
            # print(f"  denominator:   {denom:.3f}")
            # print(f"  → base_pred = {base_pred:.3f}")

            # Adjust with KE knowledge confidence
            target_kes = self.task2KEs[target]
            ke_contribs = []

            for ke in target_kes: # iterate over each KE needed for target
                if ke in ke_mastery: # If KE hasnt been seen, skip it

                    # Confidence weighting (more exposures -> more reliable)
                    exposure = ke_exposures[ke]
                    confidence = exposure / (exposure + 2)  # Laplace-style smoothing

                    # blend students mastery of KE with neutral baseline
                    contrib = confidence * ke_mastery[ke] + (1-confidence) * 0.5
                    ke_contribs.append(contrib)

                    print(f"    KE {ke}: mastery={ke_mastery[ke]:.3f}, "
                    f"exposure={exposure}, conf={confidence:.3f} "
                    f"→ contrib={contrib:.3f}")

            if ke_contribs:
                ke_adjusted = np.mean(ke_contribs)
                pred = (self.blendingRatio * base_pred + (1-self.blendingRatio) * ke_adjusted)  # blend Jaccard & KE signal
            #     print(f"  KE contribs mean = {ke_adjusted:.3f}")
            #     print(f"  FINAL pred = {self.blendingRatio}*{base_pred:.3f} + {1-self.blendingRatio}*{ke_adjusted:.3f} = {pred:.3f}")
            else:
                pred = base_pred
                # print(f"  No KE info → using base_pred = {pred:.3f}")
            
        predictions.append(pred)
        # return pd.DataFrame([predictions], columns=all_tasks)
        return pd.DataFrame([predictions])


class MLR(Model):
    '''
    ancient model that leverages multiple linear regression to generate predictions. Very slow to compute, and does not have good results, so it was dropped in favor for other models.
    '''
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
        self.df = pd.read_csv('out.csv')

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
    '''
    Attempt of using pyBKT to generate a model for the simulation. I scrapped it in favor of 
    using a seperate script and generating AUCs instead.
    '''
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