import dataPrepper as dp
import visualizer as vs
import pandas as pd

def build_KE_network(thresh: float):
    PATH = 'data/student_kes.csv'
    prep = dp.DataPrepper(PATH)
    df = prep.get_jaccards('KEs')
    print(df.head(5))

    # make some preparation work to reduce the number of unwanted clutter
    print(f'Number of total edges: ', df.shape[0])
    # drop every row with index == 0
    df = df[df.jaccard_index != 0]
    # drop every row with small index
    df = df[df.jaccard_index >= thresh]
    print(f'Number of rendered edges: ',df.shape[0])

    vis = vs.Visualizer(directed=True)
    vis.build_network(df) 
    vis.toggleEditMode()
    vis.showNetwork()

if __name__ == "__main__":
    build_KE_network(0.8)