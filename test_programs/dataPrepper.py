import pandas as pd
from itertools import combinations

class DataPrepper:      
    def __init__(self, path: str = None):
        if path is None: 
            raise ValueError("No Path is given to the Prepper!")
        self.PATH = path 
        self.df = pd.read_csv(self.PATH)

    def countOccurences(self):
        print(self.df['sid'].nunique())
    
    def countKEOccurences(self):
        task_counts = (
            self.df.groupby("KEs")["new_task_id"]
            .nunique()
            # .sort_values(ascending=False)
        )

        # Count non-missing KE values
        ke_counts = (
            self.df["KEs"]
            # .dropna()                        # remove NaN entries
            # .loc[df["KEs"].str.strip() != ""]  # remove empty strings if present
            .value_counts()                  # count each KE
        )

        print(ke_counts)


    # group the table by the task_ids and collect every entry in column of interest in a set
    def group_by_ids(self,column_of_interest: str) -> pd.DataFrame:
        return self.df.groupby('task_id')[column_of_interest].apply(set).reset_index()

    # calculate for every possible combination of ids the jaccard index of the requested column 
    def get_jaccards(self, column_of_interest: str) -> pd.DataFrame:
        ids_with_kes = self.group_by_ids(column_of_interest)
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

if __name__ == "__main__":
    prep1 = DataPrepper('Masterarbeit/data/student_kes.csv')
    # prep2 = DataPrepper('Masterarbeit/data/student_lps.csv')
    df = prep1.df
    # total number of unique students
    # total_sids = df["sid"].nunique()

    # count unique sids per task_id
    # sid_counts = df.groupby("task_id")["sid"].nunique().reset_index(name="num_sids")

    # add percentage (between 0.0 and 1.0)
    # sid_counts["percentage"] = sid_counts["num_sids"] / total_sids

    # build mapping dataframe
    # task_list = df[["task_id", "new_task_id"]].drop_duplicates()

    # assign 0-based task index
    # task_list["task_index"] = range(len(task_list))

    # merge with sid counts + percentage
    # task_list = task_list.merge(sid_counts, on="task_id")

    # sort by new_task_id
    # task_list = task_list.sort_values("new_task_id")

    # save to csv
    # task_list.to_csv("task_mapping.csv", index=False)

    prep1.countKEOccurences()
    # # pdf = prep1.get_jaccards('KEs')
    # pdf = prep1.get_scores('Score')
    # pdf = prep1.get_wide_scores()
    # print(prep1.df.nunique())

    # temp = prep1.group_by_ids("KEs")
    # temp['x_len'] = temp['KEs'].str.len()
    # print(temp['x_len'].max())


    # pdf = prep2.get_jaccards('LPs')
    # print(pdf.head(5))