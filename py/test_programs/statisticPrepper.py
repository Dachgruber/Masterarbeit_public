import scipy.stats as stats
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import dataPrepper

# Datensatz hat viele NAs, aber SuS haben hier auch nicht die LernmOeglichkeiten wahrgenommen. 
# Problem in der Diskussion ansprechen, für Auswertung ignorieren (?)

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



if __name__ == "__main__":
    dp = dataPrepper.DataPrepper('data/student_kes.csv')
    df = dp.get_scores('Score')
    stat = StatisticHelper(df)
    corr_df = stat.computeCorrelation()
    stat.generateCorrelationMatrix(corr_df)