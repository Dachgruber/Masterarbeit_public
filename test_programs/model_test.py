'''
Simulates a student taking the online-course based on the test-data available. Tests each model provided by simulating the completion of one task, predicting the outcomes of the other tasks, evaluating the error between prediction and ground truth and scoring the correctness of the prediction
'''
import pandas as pd
import math
import numpy as np
import matplotlib.pyplot as plt
import dataPrepper as prep
class TestSimulation:
    def __init__(self, testdata: pd.DataFrame):
        self.testData = testdata
        self.currentTask = 0 # start with the first task at hand
        self.groundTruth = None # will hold the actual student performance, start with one sample
        self.predictedTruth = None # will hold the predicted performance of one student

    # perform every necessary step to get the simulation ready
    def prepareTheSimulation(self):
        self.loadGroundTruth()
        self.reset()

    # randomly sample one row of the testdata to use as comparison value
    def loadGroundTruth(self):
        self.groundTruth = self.testData.sample(n=1)
        print(self.groundTruth)
    
    # reset the simulation
    def reset(self):
        self.currentTask = 0

    # step the present of simulation one task forward (changing the present)
    def step(self):
        self.currentTask += 1

    # return the past and the present as a pandas Dataframe
    def getCurrentResults(self):
        # only return the past and the present
        return self.groundTruth.iloc[:, 0:self.currentTask]

    # use this as the errorFunction. Takes two scores and returns, how well they match
    # 0 = maximal difference, 1 = maximal similarity
    def errorFunction(self, truth, pred):
        # use exponential decay, having higher penalty for smaller differences
        return math.exp(-abs(truth - pred))

    # gets a predicted dataset and calculates the score of the prediciton per task
    def scorePredictions(self, predictedTruth):
        results = []
        # only look in the future. Iterate over each future task
        for i in range(self.currentTask, len(self.groundTruth.columns)):

            truth = self.groundTruth.iloc[0][i]
            pred = predictedTruth.iloc[0][i]

            # save the score for the prediciton. we acc later so that we can plot the results
            results.append(self.errorFunction(truth, pred))
        
        return results

    # takes a list of tuples with modelnames and models, evaluates each model in the simulation and plots 
    # the resulting performance over time.
    def evaluateModel(self, modelList):

        self.prepareTheSimulation()

        model_names = []
        results_every_model = []
        # iterate over the model list, evaluating each model and saving the results
        for name, model in modelList:
            # for each model: step through the whole simulation
            result_per_model = []
            for stp in range(len(self.groundTruth.columns)):
            
                present = self.getCurrentResults()
                prediction = model.predict(present)
                # we summarize the result in one step to reduce the data into 2 dimensions (model, simstep)
                result_per_step = self.scorePredictions(prediction)
                result_per_model.append(np.mean(result_per_step)) 
                self.step()
                
            model_names.append(name)
            results_every_model.append(result_per_model)

            # do not forget to reset for the next model
            self.reset()
        
        # Plot all result lists in one figure
        plt.figure(figsize=(10, 6))  # Adjust size as needed

        for i, res in enumerate(results_every_model):
            print(res)
            plt.plot(res, label=model_names[i] if i < len(model_names) else f'Model {i+1}')

        plt.xlabel('Anzahl der bearbeiteten Aufgaben')  # Customize as needed
        plt.ylabel('Genauigkeit der Vorhersage')  # Customize as needed
        plt.title('Model Results Comparison')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        # save the fig or plot it inline
        plt.savefig("my_plot.png")
        # plt.show()

# the testModel just gives out predictions of one for every task provided
class testModel:
    def __init__(self, lenOfDataset):
        self.len = lenOfDataset

    def predict(self, present):
        return pd.DataFrame([[0] * self.len])

if __name__ == "__main__":
    PATH = 'Masterarbeit/data/student_kes.csv'
    prepper = prep.DataPrepper(PATH)
    pdf = prepper.get_wide_scores() # sid as key, task_id as columns
    # print(pdf.head(20))
    testmodel = testModel(len(pdf.columns))


    sim = TestSimulation(pdf)
    sim.evaluateModel([('TestModel', testmodel)])