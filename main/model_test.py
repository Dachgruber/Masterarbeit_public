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
        self.n_currentTask = 0 # start with the first task at hand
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
        self.n_currentTask = 0

    # step the present of simulation one task forward (changing the present)
    def step(self):
        self.n_currentTask += 1

    # return the past and the present as a pandas Dataframe
    def getCurrentResults(self):
        # only return the past, excluding the n_currentTask
        return self.groundTruth.iloc[:, 0:self.n_currentTask]

    def collapse_scores(self, d, neutral=0.5):
        """
        Turn a KE→score dict into a single number, handling NaNs safely.
        """
        if not d:
            return neutral
        vals = [v for v in d.values() if pd.notna(v)]
        if not vals:  # all NaNs
            return neutral
        return float(np.mean(vals))


    def errorFunction(self, truth: float, pred: float, method: str = "abs", **kwargs) -> float:
        """
        Compute similarity / error-based accuracy between truth and pred.

        Parameters
        ----------
        truth : float
            Ground truth value.
        pred : float
            Predicted value.
        method : str
            Name of similarity method:
            - "abs"       : 1 / (1 + |d|)
            - "exp"       : exp(-|d| / scale)
            - "linear"    : max(0, 1 - |d| / max_diff)
            - "gauss"     : exp(-d² / (2*sigma²))
            - "norm_mae"  : max(0, 1 - |d| / scale)
            - "sigmoid"   : 1 / (1 + exp(k*(|d|-1)))

        kwargs : optional parameters (scale, max_diff, sigma, k, ...)

        Returns
        -------
        float
            Similarity score in [0,1] (except some cases may go slightly below 0 if parameters are odd).
        """
        # apply: if truth is a dictionary, sum first
        if type(truth) == dict:
            truth = self.collapse_scores(truth)

        d = abs(truth - pred)

        match method:
            case "abs":
                return 1 / (1 + d)

            case "exp":
                scale = kwargs.get("scale", 1.0)
                return math.exp(-d / scale)

            case "linear":
                max_diff = kwargs.get("max_diff", 5.0)
                return max(0.0, 1 - (d / max_diff))

            case "gauss":
                sigma = kwargs.get("sigma", 1.0)
                return math.exp(-(d**2) / (2 * sigma**2))

            case "norm_mae":
                scale = kwargs.get("scale", 5.0)
                return max(0.0, 1 - d/scale)

            case "sigmoid":
                k = kwargs.get("k", 1.0)
                return 1 / (1 + math.exp(k*(d - 1)))

            case _:
                raise ValueError(f"Unknown similarity method: {method}")

    # # gets a predicted dataset and calculates the score of the prediciton per task
    # def scorePredictions(self, predictedTruth):
    #     results = []
    #     # only look in the future. Iterate over each future task
    #     for i in range(self.n_currentTask, len(self.groundTruth.columns)):

    #         truth = self.groundTruth.iloc[0][i]
    #         pred = predictedTruth.iloc[0][i]

    #         # save the score for the prediciton. we acc later so that we can plot the results
    #         results.append(self.errorFunction(truth, pred))

    #     return results


    def scorePrediction(self, predictedTruth: float, method: str, **kwargs) -> float:
        '''
        takes a prediction and compares it to the result of the current task using the provided method
        '''
        truth = self.groundTruth.iloc[0][self.n_currentTask ]
        pred = predictedTruth.iloc[0]
        error = self.errorFunction(truth, pred, method, **kwargs) 

        if np.isnan(error):
            raise ArithmeticError(f'Scoring truth: {truth} and pred: {pred} resulted in {error}, which is bad.')
        return error



    def evaluateModel(self, modelList: list, numOfTestStudents: int):
        '''
        takes a list of tuples with modelnames and models, evaluates each model in the simulation and plots 
        the resulting performance over time.
        '''
        # draw some teststudents and save it into the testing pool. Then, do the other prep work
        self.testStudentPool = self.testData.sample(n=numOfTestStudents, random_state=42)
        self.prepareTheSimulation()

        # used for displaying the graph at the end
        model_names = []
        results_every_model = []

        # iterate over the model list, evaluating each model and saving the results
        for name, model in modelList:
            # for each model: step through the whole simulation
            result_per_model = []
            # prepare a "bucket-list" for the model, that hold the result in each task
            model_result_per_step = [0] * len(self.groundTruth.columns)

            # we need to test multiple test students to get a reliable result
            for n_std in range(numOfTestStudents): 
                # get a new sample student
                self.loadGroundTruth()
                 # reset each time to start at task 0
                self.reset()

                # for stp in range(len(all_tasks)):
                for stp in range(len(self.groundTruth.columns)):
                    print(f'\n{name}: Working on Step {stp} of Student {n_std}: {self.groundTruth.index.values.astype(int)[0]}')
                   
                    present = self.getCurrentResults()
                    print(f" Current Task: {self.n_currentTask } with KEs: { self.groundTruth.iloc[0][self.n_currentTask ]}")
                    prediction = model.predict(present, self.groundTruth.columns[self.n_currentTask]) # give the model the present values and the current task name

                    # score the predictions, give out error for the current task
                    error = self.scorePrediction(prediction, method = "gauss", sigma = 1.0 )
                    if np.isnan(error):
                        raise ArithmeticError(f'Final Result is: {model_result_per_step[stp]}, having error: {error}')
                        
                    # save the result for every step in the prediction. 
                    model_result_per_step[stp] += (error)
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

        plt.xlabel('Anzahl der bearbeiteten Aufgaben') 
        plt.ylabel('Genauigkeit der Vorhersage')
        plt.title('Model Results Comparison')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        # save the fig or plot it inline
        # plt.savefig("Plot_Simulation.png")
        plt.show()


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
    ],32)


    # Plot the different error functions
    # Range of prediction errors (|truth - pred|)
    # d_values = np.linspace(0, 5, 200)

    # methods = {
    #     "abs": {},
    #     "exp": {"scale": 1},
    #     "linear": {"max_diff": 5},
    #     "gauss": {"sigma": 1},
    #     "norm_mae": {"scale": 5},
    #     "sigmoid": {"k": 2},
    # }

    # plt.figure(figsize=(10, 6))
    # for name, params in methods.items():
    #     sims = [sim.errorFunction(0, d, method=name, **params) for d in d_values]
    #     plt.plot(d_values, sims, label=name)

    # plt.title("Comparison of Similarity/Error Functions")
    # plt.xlabel("Absolute Error |truth - pred|")
    # plt.ylabel("Similarity Score")
    # plt.legend()
    # plt.grid(True)
    # plt.show()

    # sim.evaluateModel([
    #     ('Identity of 0', mdl1),
    #     ('D6 Dice Throw',mdl2),
    #     ('Jaccard Indices',mdl3),
    #     ('MLR', mdl4)
    #     ],10)