'''
Simulates a student taking the online-course based on the test-data available. Tests each model provided by simulating the completion of one task, predicting the outcomes of the other tasks, evaluating the error between prediction and ground truth and scoring the correctness of the prediction
'''
import pandas as pd
import math
import numpy as np
import random
import matplotlib.pyplot as plt
import models
import utils
class TestSimulation:
    def __init__(self, testdata: pd.DataFrame):
        self.testData = testdata
        self.currentTask = 0 # start with the first task at hand
        self.groundTruth = None # will hold the actual student performance, start with one sample
        self.predictedTruth = None # will hold the predicted performance of one student
        self.testStudentPool = self.testData.sample(n=10, random_state=42)

    # perform every necessary step to get the simulation ready
    def prepareTheSimulation(self):
        self.loadGroundTruth()
        self.reset()

    # randomly sample one row of the testdata to use as comparison value
    def loadGroundTruth(self):
        self.groundTruth = self.testStudentPool.sample(n=1)
        # self.groundTruth = self.testData.head(1)
    


    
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

    def collapse_scores(self, d, neutral=0.5):
        """Turn a KE→score dict into a single number, handling NaNs safely."""
        if not d:
            return neutral
        vals = [v for v in d.values() if pd.notna(v)]
        if not vals:  # all NaNs
            return neutral
        return float(np.mean(vals))

    # use this as the errorFunction. Takes two scores and returns, how well they match
    # 0 = maximal difference, 1 = maximal similarity
    def errorFunction(self, truth, pred):

        # apply: if truth is a dictionary, sum first
        if type(truth) == dict:
            truth = self.collapse_scores(truth)

        # use exponential decay, having higher penalty for smaller differences
        return math.exp(-abs(truth - pred))
        # this is a less harsh error function
        # return 1 / (1 + abs(truth - pred)) 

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

    # same logic as above, but only for i = currentTask
    def scoreOnlyNextPrediction(self, predictedTruth):
        truth = self.groundTruth.iloc[0][self.currentTask ]
        pred = predictedTruth.iloc[0]
        error = self.errorFunction(truth,pred) 
        if np.isnan(error):
            raise ArithmeticError(f'Scoring truth: {truth} and pred: {pred} resulted in {error}, which is bad.')
        return error


    # takes a list of tuples with modelnames and models, evaluates each model in the simulation and plots 
    # the resulting performance over time.
    def evaluateModel(self, modelList, numOfTestStudents, predOnlyNextTask = False):
        self.testStudentPool = self.testData.sample(n=numOfTestStudents, random_state=42)

        self.prepareTheSimulation()

        model_names = []
        results_every_model = []
        # iterate over the model list, evaluating each model and saving the results
        for name, model in modelList:
            # for each model: step through the whole simulation
            result_per_model = []
            # prepare a "bucket-list" for the model, that hold the result in each step
            model_result_per_step = [0] * len(self.groundTruth.columns)
            # we need to test multiple test students to get a reliable result
            for n_std in range(numOfTestStudents): 
                # get a new sample student
                self.loadGroundTruth()
                 # reset each time to start at task 0
                self.reset()

                all_tasks = model.df.columns.tolist()
                # TODO: I somehow fucked up the two for loops. These should sync, so that both either work with groundTruth or all_tasks to handel missing values
                # for stp in range(len(all_tasks)):
                for stp in range(len(self.groundTruth.columns)):
                    print(f'\n{name}: Working on Step {stp} of Student {n_std}: {self.groundTruth.index.values.astype(int)[0]}')
                   

                    present = self.getCurrentResults()
                    print(f" Current Task: {self.currentTask } with KEs: { self.groundTruth.iloc[0][self.currentTask ]}")
                    prediction = model.predict(present, self.groundTruth.columns[self.currentTask]) # give the model the present values and the current task name

                    # print("Expected columns:", len(self.groundTruth.columns))
                    # print("Predicted columns:", len(prediction.columns))

                    # if only the next task should be considered, score accordingly
                    if predOnlyNextTask:
                        error_list = self.scoreOnlyNextPrediction(prediction)
                    else:
                        # score the predictions, give out every error for every future task
                        error_list = self.scorePredictions(prediction)

                    # save the result for every step in the prediction. 
                    # calculate the mean of the error list to get the average error of the prediction
                    # sum to the previous results
                    mean = np.mean(error_list)
                    if np.isnan(mean):
                        raise ArithmeticError(f'Final Result is: {model_result_per_step[stp]}, having Errors: {error_list} with mean: {np.mean(error_list)}')
                    model_result_per_step[stp] += (mean)
                    self.step()
                # end of simulation of 1 student
            # end of simulation of every student
            # as we added the errors for every test students, divide by the number to get the average
            model_result_per_step = np.divide(model_result_per_step, numOfTestStudents)
            

            # save the name of the tested model and the result in a seperate list, after testing every student    
            model_names.append(name)
            results_every_model.append(model_result_per_step)

        # end of simulation of every model           
        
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
class identityModel:
    def __init__(self, lenOfDataset):
        self.len = lenOfDataset

    def predict(self, present):
        return pd.DataFrame([[0] * self.len])

class diceThrow:
    def __init__(self, lenOfDataset):
        self.len = lenOfDataset

    def predict(self, present):
        return pd.DataFrame([[random.randint(0,6)] * self.len])

if __name__ == "__main__":
    PATH = 'Masterarbeit/data/student_kes.csv'
    prepper = utils.DataPrepper(PATH)
    pdf = prepper.get_wide_scores_per_KE() # sid as key, task_id as columns
    lenOfDataset = len(pdf.columns)
    # print(pdf.head(20))
    # mdl1 = identityModel(lenOfDataset)
    # mdl2 = diceThrow(lenOfDataset)

    # mdl3 = models.JaccardModel(lenOfDataset)
    # mdl3.prep()

    # mdl4 = models.MLR(lenOfDataset, reCompute=False)
    # mdl4.prep()

    # mdl5 = models.BKT()
    # mdl5.prep()
    
    mdl6 = models.newJaccardModel(lenOfDataset, blendingRatio = 0.5)
    mdl6.prep()

    sim = TestSimulation(pdf)
    sim.evaluateModel([
        ('new Jaccard', mdl6)
    ],100, True)
    # sim.evaluateModel([
    #     ('Identity of 0', mdl1),
    #     ('D6 Dice Throw',mdl2),
    #     ('Jaccard Indices',mdl3),
    #     ('MLR', mdl4)
    #     ],10)