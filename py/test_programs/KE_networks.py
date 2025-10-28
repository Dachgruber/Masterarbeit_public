import dataPrepper as dp
import visualizer as vs
import pandas as pd

# builds a network out of the Knowledge Elements, connecting tasks by the jaccard-index.
# thresh: specifies the threshhold of indices included in the network
# inverted: True if network should include the indices lower then the threshhold 
# drop_zero: True if network should drop connections with index 0
def build_ke_network(thresh: float, inverted: bool, drop_zero: bool):
    ''' Builds a network out of the knowledge elements, connecting the tasks by the jaccard-index.
        thresh: specifies the threshhold of indices included in the network
        inverted: True if network should include the indices lower then the threshhold 
        drop_zero: True if network should drop connections with index 0 '''
    PATH = 'Masterarbeit/data/student_kes.csv'
    prep = dp.DataPrepper(PATH)
    df = prep.get_jaccards('KEs')
    print(df.head(5))

    # make some preparation work to reduce the number of unwanted clutter
    print('Number of total edges: ', df.shape[0])
    # drop every row with index == 0
    if drop_zero:
        df = df[df.jaccard_index != 0]
    # drop every row with small index
    if inverted: 
        df = df[df.jaccard_index <= thresh]
    else:
        df = df[df.jaccard_index >= thresh]

    print('Number of rendered edges: ',df.shape[0])

    vis = vs.Visualizer(directed=True)
    vis.build_network(df)
    vis.toggleEditMode()
    vis.showNetwork()

if __name__ == "__main__":
    build_ke_network(0.7, False, True)