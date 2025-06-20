import dataPrepper as dp
import visualizer as vis
import statisticPrepper as stp
import pandas as pd

def generate_df():
    # first, get the jaccard indices for the different tasks
    PATH = 'data/student_kes.csv'
    prep = dp.DataPrepper(PATH)
    df = prep.get_jaccards('KEs')
    # print(df.head(5))

    # then, get the score correlations for the different tasks
    stat = stp.StatisticHelper(prep.get_scores('Score'))
    corr_df = stat.computeCorrelation()
    corr_df['task_id2'] = corr_df.index
    melted = corr_df.melt(id_vars = 'task_id2', var_name = 'task_id1', value_name = 'correlation')
    # print(melted.head(5))

    # at last, append the correlations to the jaccard indices
    concat_df = pd.merge(df, melted, on=['task_id1', 'task_id2'], how='left')
    # concat_df = pd.concat([df, melted['correlation']])
    # print(concat_df.head(5))
    return concat_df

def split_df_into_buckets(merged_df):
    # we split the df into 4 categories: 
    # 1. high correlation, high jaccardi
    # 2. high correlation, low jaccardi
    # 3. low correlation, high jaccardi
    # 4. low correlation, low jaccardi
    
    # high and low gets defined using the following threshholds:
    corr_thresh_high = 0.5
    corr_thresh_low = 0.1
    jacc_thresh_high = 0.7
    jacc_thresh_low = 0.3

    # Boolean masks
    # for correlation, respect positives and negatives
    high_corr = merged_df['correlation'].abs() >= corr_thresh_high 
    low_corr  = merged_df['correlation'].abs() <= corr_thresh_low

    high_jaccard = merged_df['jaccard_index'] >= jacc_thresh_high
    low_jaccard  = merged_df['jaccard_index'] <= jacc_thresh_low

    # Split into 4 DataFrames
    df_high_corr_high_jaccard = merged_df[high_corr & high_jaccard]
    df_high_corr_low_jaccard  = merged_df[high_corr & low_jaccard]
    df_low_corr_high_jaccard  = merged_df[low_corr & high_jaccard]
    df_low_corr_low_jaccard   = merged_df[low_corr & low_jaccard]

    print(f'\nHigh Correlation and High Jaccard:\n', df_high_corr_high_jaccard)
    print(f'\nHigh Correlation and Low Jaccard:\n', df_high_corr_low_jaccard)
    print(f'\nLow Correlation and High Jaccard:\n', df_low_corr_high_jaccard)
    print(f'\nLow Correlation and Low Jaccard:\n', df_low_corr_low_jaccard)





if __name__ == "__main__":
    # df = generate_df()
    # split_df_into_buckets(df)

    PATH = 'Masterarbeit/data/student_kes.csv'
    dpo = dp.DataPrepper(PATH)
    df = dpo.get_scores('Score')
    print(df.Score.value_counts())