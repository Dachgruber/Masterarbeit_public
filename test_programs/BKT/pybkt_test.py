from pyBKT.models import Model
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# load the csv into a df
df = pd.read_csv('Masterarbeit/data/student_kes.csv')
df['correct'] = (df['Score'] >= 3).astype(int) # fill in a correct 0/1 param for the BKT
print(df.head(5))

# init the model and set the seed for replicability
model1 = Model(seed = 42, num_fits = 1)
model2 = Model(seed = 42, num_fits = 1)

# specify defaults so that the model doesnt kill itself
defaults = {
            'user_id': 'sid',
            'skill_name': 'KEs',
            'correct': 'correct',
            'problem_id': 'task_id'
        }

# train a simple BKT model on the dataframe
model1.fit(data = df, defaults = defaults)

# alternativly, one can fit the model to each unique skill
skill_list = list(df['KEs'].unique())

# for s in skill_list :
#     model2.fit(df, skills = s,defaults = defaults)


