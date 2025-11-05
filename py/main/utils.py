# import everything needed for data analysis
from pyvis.network import Network
from itertools import combinations

from tqdm import tqdm
import pandas as pd
import networkx as nx
import random
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

import time
# import torch
# import torch.nn as nn
# from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from pyBKT.models import Model as bktModel
'''
takes a path and performs necessary steps to load the data in the needed format
'''
class DataPrepper:      
    def __init__(self, path: str = None, assistment = False):
        if path is None: 
            raise ValueError("No Path is given to the Prepper!")
        self.PATH = path 
        if assistment:
            print("--------------ASSISTMENT DATASET DETECTED-------------")
            self.df = pd.read_csv(self.PATH,encoding='mbcs').fillna(0)
            self.prepareNonSkillBuilderAssistment()
        else:
            self.df = pd.read_csv(self.PATH).fillna(0) # fill the nan-values with 0s (equal to "KE not shown") to streamline the analysis

    # prepares the non SkillBuilder dataset from the ASSISTment program to use our naming convention
    def prepareNonSkillBuilderAssistment(self):
        self.df = self.df.rename(columns={
            'user_id': 'sid',
            # 'problem_id': 'task_id', # each problem only requires one skill at a time, so use assistment instead
            'assistment_id': 'task_id',
            'skill_name': 'KEs',
            'correct': 'Score'
        })

        # split KEs into list
        self.df['KEs'] = self.df['KEs'].str.split(',')

        # explode so each skill gets its own row
        df_exploded = self.df.explode('KEs', ignore_index=True)

        # Clean up whitespace if needed
        df_exploded['KEs'] = df_exploded['KEs'].str.strip()

        # Select only the necessary columns to reduce storage space
        self.df = df_exploded[['sid','task_id','KEs','Score']] 
        self.df['new_task_id'] = pd.factorize(self.df["task_id"])[0] + 1 # this is extremly scuffed, but it works for generating the new_task_id

        # drop rows with no interpretable data entries. Also, only select first 5000
        self.df = self.df.replace('', np.nan).dropna().sort_values(by='KEs').head(100000)
        print(f"[DAPRP] generating Dataframe with\n {self.df.nunique()}")

    # prepares the SkillBuilder dataset from the ASSISTment program to use our naming convention
    def prepareSkillBuilderAssistment(self):
        # rename the columns we actually need for the Jaccard Models
        self.df = self.df.rename(columns={
            'user_id': 'sid',
            # 'problem_id': 'task_id', # each problem only requires one skill at a time, so use assistment instead
            'assistment_id': 'task_id',
            'skill_name': 'KEs',
            'correct': 'Score'
        })
        # only select these to greatly reduce memory usage
        self.df = self.df[['sid','task_id','KEs','Score']]#.sample(n=1000, random_state=42) # temporaly select only 100
        self.df['new_task_id'] = pd.factorize(self.df["task_id"])[0] + 1 # this is extremly scuffed, but it works for generating the new_task_id
        self.df = self.df.reset_index(drop=True)

        # For debug purposes, only select a few students so that my PC doesnt kill itself (otherwise this operation WILL devour the RAM)
        only_select_a_few = True
        NUM_OF_STUDENTS = 1200
        NUM_OF_TASKS = 600
        if (only_select_a_few):
            
            # --- assume df is your dataframe with ['sid', 'task_id'] ---
            df_unique = self.df.drop_duplicates(subset=['sid', 'task_id'])

            # keep only students who did at least 50 tasks (adjustable)
            df_filtered = (
                df_unique.groupby('sid')
                .filter(lambda g: g['task_id'].nunique() >= 5)
            )

            # count how many students per task
            task_counts = (
                df_filtered.groupby('task_id')['sid']
                .nunique()
                .sort_values(ascending=False)
            )

            # helper function: given task subset, return students who did all of them
            def students_with_all(tasks, df_):
                sid_counts = (
                    df_[df_['task_id'].isin(tasks)]
                    .groupby('sid')['task_id']
                    .nunique()
                )
                return sid_counts[sid_counts == len(tasks)].index

            # search for densest square block
            best_score = 0
            best_students = None
            best_tasks = None

            for n_tasks in range(80, 10, -5):  # try smaller sets gradually
                candidate_tasks = task_counts.head(n_tasks).index
                students = students_with_all(candidate_tasks, df_filtered)
                n_students = len(students)
                
                # "density score" = min(n_students, n_tasks)
                if n_students and min(n_students, n_tasks) > best_score:
                    best_score = min(n_students, n_tasks)
                    best_students = students
                    best_tasks = candidate_tasks
                    print(f"Found {n_students} students with all {n_tasks} tasks.")
                    if n_students > 2 * n_tasks:
                        break  # already large enough

            # final reduced dataset
            df_reduced = df_filtered[
                df_filtered['sid'].isin(best_students) &
                df_filtered['task_id'].isin(best_tasks)
            ]

            print(f"\n✅ Selected block: {len(best_students)} students x {len(best_tasks)} tasks")
            print(f"✅ Total rows: {len(df_reduced)}")
            raise AssertionError("Break here please")

            # randomly select 20 unique student IDs
            selected_sids = self.df["sid"].drop_duplicates().sample(n=NUM_OF_STUDENTS, random_state=42)
            # filter the dataframe to only include these students
            df_subset = self.df[self.df["sid"].isin(selected_sids)]

            # same with tasks_ids, but sample in the already selected sids
            sampled_task_ids = df_subset['task_id'].drop_duplicates().sample(n=NUM_OF_TASKS, random_state=42)
            
            df_subset = df_subset[df_subset['task_id'].isin(sampled_task_ids)]
            print(df_subset.shape)
            print(df_subset)
            
            # assign to df and reset the index
            self.df = df_subset
            self.df = self.df.reset_index(drop=True)
        
        print(f"[DAPRP] generating Dataframe with\n {self.df.nunique()}")

    # group the table by the task_ids and collect every entry in column of interest in a set
    def _group_by_ids(self,column_of_interest: str) -> pd.DataFrame:
        return self.df.groupby('task_id')[column_of_interest].apply(set).reset_index()

    # calculate for every possible combination of ids the jaccard index of the requested column 
    def get_jaccards(self, column_of_interest: str) -> pd.DataFrame:
        ids_with_kes = self._group_by_ids(column_of_interest)
        jaccard_list = []

        # iterate over the whole dataframe, finding every possible combination of two task_ids to compare
        for (id1,row1) , (id2,row2) in combinations(ids_with_kes.iterrows(),2):
            # unpack the rows to get the sets
            ke_set1 = row1[column_of_interest]
            ke_set2 = row2[column_of_interest]

            # compute the Jaccard index as a metric for similarity. 
            # If union is 0, index should be zero as the two sets are not similar at all
            intersection = len(ke_set1.intersection(ke_set2))
            union = len(ke_set1.union(ke_set2))

            jaccard_index = intersection / union if union > 0 else 0

            # save the jaccard_indexes for later
            round_to_digit = 2
            jaccard_list.append({
                'task_id1' : row1['task_id'],
                'task_id2' : row2['task_id'],
                'jaccard_index' : round(jaccard_index,round_to_digit)
            })

        return pd.DataFrame(jaccard_list)

    # alternative shape for the jaccards. Move them into a matrix to make the lookup easier
    def get_jaccard_matrix(self):
        print("[UTILS] PREPARING JACCARD MATRIX")
        long_df = self.get_jaccards('KEs')
        print(f"[UTILS] length of long_df: {long_df.shape}, {long_df.head(10)}")
        matrix = pd.pivot_table(
            long_df, 
            values="jaccard_index", 
            index="task_id1", 
            columns="task_id2", 
            fill_value=0
        )

        # Make sure matrix is symmetric and complete
        all_tasks = sorted(set(matrix.index).union(matrix.columns))
        matrix = matrix.reindex(index=all_tasks, columns=all_tasks, fill_value=0)

        # Fill lower triangle to make symmetric
        for t1 in all_tasks:
            for t2 in all_tasks:
                if pd.isna(matrix.loc[t1, t2]) or matrix.loc[t1, t2] == 0:
                    matrix.loc[t1, t2] = matrix.loc[t2, t1]
        return matrix



    # group the data by tasks and sum the scores to measure overall performance in task
    # return a df with students performance in each task 
    def get_scores(self, column_of_interest) -> pd.DataFrame:
        # use sid, taskid, new taskid as index, sum the score and flatten the index after
        ids_with_kes = self.df.groupby(['sid','task_id','new_task_id'])[['Score']].sum().reset_index()
        return ids_with_kes #.sort_values(['sid','task_id'])

    # strucure the data with the students as keys and the tasks as columns. Put the scores into the cells
    def get_wide_scores(self) -> pd.DataFrame:
        score_df = self.get_scores('Score')
        df_wide = score_df.pivot(index= 'sid', columns = 'task_id', values = 'Score').fillna(0)
        return df_wide


    # for the new simulation: get scores for each KE, not aggregated over the KEs. Puts a dictionary in the KE_Score column
    def get_scores_per_KE(self,column_of_interest) -> pd.DataFrame:
        # print(self.df.head(5))
        ids_with_kes = (
            self.df
            .groupby(['sid','task_id','new_task_id'])
            .apply(lambda g: {ke: score for ke, score in zip(g['KEs'], g['Score'])})
            .reset_index(name='KE_Scores')
        )
        return ids_with_kes
    # structure the data with sid as keys, task as columns, KE_scores-dicts as cell values
    def get_wide_scores_per_KE(self) -> pd.DataFrame:
        score_df = self.get_scores_per_KE('Score')
        df_wide = score_df.pivot(index= 'sid', columns = 'task_id', values = 'KE_Scores')# do not use .fillna(0)
        # replace NaN with empty dicts
        df_wide = df_wide.applymap(lambda x: x if isinstance(x, dict) else {})
        return df_wide



    # generates a mapping of {task: [KEs]} to look up which KEs are in which task
    def get_task2KE_map(self) -> dict:
        print("[UTILS] Computing task2KE Map")
        task_df = self._group_by_ids("KEs")
        mapping = {}

        for _, row in task_df.iterrows():
            task = row["task_id"]
            kes_dict = row["KEs"]
            if isinstance(kes_dict, set):
                kes = list(kes_dict)
            else:
                kes = []
            mapping[task] = kes

        return mapping



'''
Visualizes a graph from manual input or CSV-data using pyvis (visjs). 
'''
class Visualizer:

    def __init__(self,directed):
        self.net = Network(directed=directed, height='800px', width='100%', bgcolor='#222222', font_color='white', select_menu=True, filter_menu=True)
        self.net.inherit_edge_colors(True)
        self.net.force_atlas_2based(gravity=-300)
        self.layout = None

    def _getRandomColour(self,palette = None):
        if palette is None:
            palette = ['#00c522', '#0b9212', '#ffc700', '#f5ee94', '#b10a0a']
        return random.choice(palette)

    # adds a new Node to the Network
    def addNewNode(self,nodeName):
        self.net.add_node(nodeName)

    # adds a new Edge inbetween two Nodes
    def addNewEdge(self,fromNode, toNode):
        self.net.add_edge(fromNode, toNode)

    def loadDefaultNetwork(self,size):
        self.net.add_nodes([str(i) for i in range(size)])
        for i in range (size):
            for e in range (i+1, size):
                self.net.add_edge(i,e, label="hehe")

    # Display the network
    def showNetwork(self):
        self.net.toggle_physics(True)
        self.net.show("default.html", notebook=False)

    def toggleEditMode(self,enabled=True):
        self.net.show_buttons(filter_=['physics'])

    def togglePhysics(self,enabled=True):
        self.net.toggle_physics(enabled)   
    
    def setLayout(self, form):
        match form:
            case "circle":
                self.layout = 'circle'
            case _:
                self.layout = None

    # loads a network from a csv file
    def loadFromCSV(self,path):
        df = pd.read_csv(path) 
        self.build_network(df)
    
    def build_network(self,df:pd.DataFrame):
        # try to find unique nodes in the csv and add to the network
        # Note: column with indices 0 and 1 should contain the node ids
        unique_nodes = set(df.iloc[:,0]).union(set(df.iloc[:,1]))

        # check, if specific layout is needed
        # if self.layout.equals('circle'):
        #     pass
            # G = nx.

        for node in unique_nodes:
            self.net.add_node(node, label=node, color=self._getRandomColour(), value=1)

        for _, row in df.iterrows():
            self.net.add_edge(row.iloc[0], row.iloc[1], value=row.iloc[2],label=str(row.iloc[2]),arrowStrikethrough = False)

'''
takes a dataframe and performs statistic operations on it
'''
class StatisticHelper:
    def __init__(self,df: pd.DataFrame):
        self.df = df

    # compute the correlation between the tasks
    def computeCorrelation(self):
        # first, pivot the table to wide format
        df_wide = self.df.pivot(index= 'sid', columns = 'task_id', values = 'Score')
        corr = df_wide.corr('spearman')
        return corr
        
    # test, if pairs of kes have relevance. 
    # Testen, ob Pärchen von KEs zusammen eine hohe Aussagekraft habe
    def generateCorrelationMatrix(self,df):
        
        # plt.matshow(df)
        f, ax = plt.subplots(figsize=(20,16))
        sns.heatmap(df,
        cmap = sns.diverging_palette(220,10, as_cmap= True),
        vmin = -1.0,
        vmax = 1.0,
        square = True,
        ax=ax)

        plt.show()

    # prints a description for the df in wide format
    def describeWideDf(self):
        df_wide = self.df.pivot(index= 'sid', columns = 'task_id', values = 'Score').fillna(0)
        print(df_wide.describe().T[['mean', 'std', 'min', 'max']])
        print(f'Number of rows: {df_wide.shape[0]}')

    # perform multiple regression to test, if pairs of kes have relevance
    def computeMultipleRegression(self):
        # pivot to wide format, having task_ids as columns and s_ids as rows. The score gets filled in the cells, NaNs get replaced by 0
        # this df has around 170 rows
        df_wide = self.df.pivot(index= 'sid', columns = 'task_id', values = 'Score').fillna(0)

        # use gpu if available and set up the learning parameters
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using {device} for computation")

        predictor_size = 2  # how many tasks to combine as predictors
        epochs = 100
        lr = 0.01

        batch_size = 32 # use 16 or 32, higher values will result in less learning as I only have 170 rows to learn on

        best_loss = float('inf')
        patience = 5
        no_improve = 0

        results = []
        
        # progress bar stuff
        tqdm_iterator = tqdm(df_wide.columns, desc="Target tasks")

        # we pre-filter with correlations, so that we do not train on non promising combinations
        corr_matrix = df_wide.corr()

        for target_task in tqdm_iterator:
            # All other tasks that could act as predictors
            success = False  # Track whether we had at least one valid predictor combo

            # look into the corr matrix and only get the possible tasks with a correlation of over 0.2
            top_predictors = corr_matrix[target_task].drop(target_task ).abs()
            top_predictors = top_predictors[top_predictors > 0.2].index

            # other_tasks = [col for col in df_wide.columns if col != target_task]

            for predictor_combo in combinations(top_predictors, predictor_size):
                
                # Prepare input and output
                X_df = df_wide[list(predictor_combo)]
                y_df = df_wide[[target_task]]
                # if predictors do not vary, this combo is not useful for learning
                if X_df.std().sum() < 0.5 * len(predictor_combo):
                    continue  # skip this predictor combo
                
                scaler_X = StandardScaler()
                scaler_y = StandardScaler()

                X_scaled = scaler_X.fit_transform(X_df)
                y_scaled = scaler_y.fit_transform(y_df)

                X = torch.tensor(X_df.values, dtype=torch.float32).to(device)
                y = torch.tensor(y_df.values, dtype=torch.float32).to(device)

                # DataLoader setup
                dataset = TensorDataset(X, y)
                loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

                # Model: simple linear regression using one linear layer
                model = nn.Linear(len(predictor_combo), 1).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)
                criterion = nn.MSELoss()

                # Train with early stopping
                for epoch in range(epochs):
                    model.train()
                    total_loss = 0
                    for batch_X, batch_y in loader:
                        optimizer.zero_grad()
                        y_pred = model(batch_X)
                        loss = criterion(y_pred, batch_y)
                        total_loss += loss.item()

                        if loss.item() < best_loss - 1e-4:
                            best_loss = loss.item()
                            no_improve = 0
                        else:
                            no_improve += 1
                        if no_improve > patience:
                            break
                        
                        loss.backward()
                        optimizer.step()
                    avg_loss = total_loss / len(loader)
                # if epoch % 10 == 0 or epoch == epochs - 1:
                         # print(f"Epoch {epoch:4d} | Avg Loss: {avg_loss:.6f}")
                # Evaluate
                with torch.no_grad():
                    y_pred_full = model(X)
                    y_pred_np = scaler_y.inverse_transform(y_pred_full.detach().cpu().numpy()) # revert the standard transformation
                    y_true_np = y.cpu().numpy()
                    r2 = r2_score(y_true_np, y_pred_np)

                # Live tqdm update
                desc = f"Target: {target_task} | Predictors: {','.join(predictor_combo)} | Loss: {avg_loss:.6f}"
                # include the current R² as well
                desc += f" | R²: {r2:.4f}"
                tqdm_iterator.set_description(desc)

                # Save result
                results.append({
                    'target': target_task,
                    'predictors': predictor_combo,
                    'r_squared': r2,
                    'loss': avg_loss
                })
                success = True

            # If no models were added for this target, add a fallback row
            if not success:
                results.append({
                    'target': target_task,
                    'predictors': (),
                    'r_squared': 0.0,
                    'loss': float('inf')
                })

        results_df = pd.DataFrame(results)
        return results_df

    # performs bayesian knowledge tracing algorithm
    def bkt(self): 
        model = bktModel(num_fits = 1)

def generate_corrMatrix():
    PATH = 'Masterarbeit/data/student_kes.csv'
    dp = DataPrepper(PATH)
    df = dp.get_scores('Score')
    stat = StatisticHelper(df)
    corr_df = stat.computeCorrelation()
    stat.generateCorrelationMatrix(corr_df)

def compute_mlr():
    PATH = 'Masterarbeit/data/student_kes.csv'
    dp = DataPrepper(PATH)
    df = dp.get_scores('Score')
    
    stat = StatisticHelper(df)
    stat.describeWideDf()
    r2_df = stat.computeMultipleRegression()
    sorted_r2_df = r2_df.sort_values(by="r_squared", ascending = False)
    sorted_r2_df.to_csv('out.csv')
    print("\nTop 10 predictive task combinations:")
    print(sorted_r2_df.head(10))


'''
main program. Loads in the data, performs all necessary steps on it and outputs it into a interpretable diagram
'''
if __name__ == "__main__":
    PATH = 'Masterarbeit/data/student_kes.csv'
    # PATH_ASSISTMENT_SB = 'Masterarbeit/data/skill_builder_data_corrected_collapsed.csv'
    # PATH_ASSISTMENT_NSB = 'Masterarbeit/data/non_skill_builder_data_new.csv'
    # dp = DataPrepper(PATH_ASSISTMENT_NSB, assistment = True)
    dp = DataPrepper(PATH_ASSISTMENT)
    # dp.prepareAssistment()

    df = dp.df

    
    # dp = DataPrepper(PATH)
    # df = dp.get_scores('Score')
    # stat = StatisticHelper(df)
    #df = dp.get_jaccards('KEs')
    # stat.describeWideDf()
    # mapping = dp.task2KEs()
    print(df.head(10))
    # print(mapping)

    # print(dp.get_wide_scores_per_KE()['p_ls1_ea1_201_text'])
    # print(dp.get_task2KE_map()['p_ls1_ea1_201_text'])