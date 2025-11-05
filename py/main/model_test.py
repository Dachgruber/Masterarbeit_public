'''
Simulates a student taking the online-course based on the test-data available. Tests each model provided by simulating the completion of one task, predicting the outcomes of the other tasks, evaluating the error between prediction and ground truth and scoring the correctness of the prediction
'''
import pandas as pd
import math
import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import models
import utils

from sklearn.metrics import roc_auc_score
class TestSimulation:
    def __init__(self, testdata: pd.DataFrame = pd.DataFrame(), bucket: str = "cold", method: str = "abs", **kwargs):
    
        self.testData = testdata
        self.n_currentTask = 0 # start with the first task at hand
        self.groundTruth = None # will hold the actual student performance, start with one sample
        self.predictedTruth = None # will hold the predicted performance of one student
        self.testStudentPool = None # will hold the testStudents to use for the simulation
        self.currentStudentIndex = 0
        self.bucket = bucket
        self.method = method
        self.methodArgs = kwargs['methodArgs']

        # Precompute solved-task counts per student
        self.solved_counts = self.testData.applymap(lambda x: bool(x)).sum(axis=1)

    # perform every necessary step to get the simulation ready
    def prepareTheSimulation(self, numOfTestStudents, bucket = "cold"):
        self.sampleStudents(bucket= bucket, n=numOfTestStudents)
        self.loadGroundTruth()
        self.reset()

    def sampleStudents(self, bucket: str, n:int, randomState: int = 42):
        """
        Selects students based on how many tasks they've solved.
        Buckets:
          - "cold": 0-20 tasks
          - "mid": 21-40 tasks
          - "long": 41-55 tasks
          - "complete": > 55
          - "all": every student available
        """
        if bucket == "cold":
            pool = self.testData[(self.solved_counts >= 0) & (self.solved_counts <= 20)]
        elif bucket == "mid":
            pool = self.testData[(self.solved_counts >= 21) & (self.solved_counts <= 40)]
        elif bucket == "long":
            pool = self.testData[(self.solved_counts >= 41) & (self.solved_counts <= 55)]
        elif bucket == "complete":
            pool = self.testData[(self.solved_counts > 55)]
        elif bucket == "all":
            pool = self.testData
        else:
            raise ValueError(f"Unknown bucket '{bucket}'. Use 'cold', 'mid', or 'long'.")

        if n > len(pool):
            raise ValueError(f"Not enough students in bucket '{bucket}' (requested {n} + 1, available {len(pool)}).")

        self.testStudentPool = pool.sample(n=n+1, random_state=42, replace = False) # hardcoded the randomstate just to make sure
        self.testStudentPool = self.testStudentPool.sort_values('sid').reset_index(drop=True) # sort to ensure deterministic picking later
        return self.testStudentPool


    # randomly sample one row of the testdata to use as comparison value
    def loadGroundTruth(self):
        if self.testStudentPool is None:
            raise RuntimeError("No students sampled yet. Call sampleStudents() first.")

        # replace the randomness with oredered sampling   
        # self.groundTruth = self.testStudentPool.sample(n=1, replace = False)

        # take the studend at current index
        student = self.testStudentPool.iloc[[self.currentStudentIndex]]

        # Update Index with overflow(modolo)
        self.currentStudentIndex = (self.currentStudentIndex + 1) % len(self.testStudentPool)

    
        self.groundTruth = student
        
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

    def collapse_scores(self, d, neutral=0):
        """
        Turn a KE→score dict into a single number, handling NaNs safely.
        """
        if not d:
            return neutral
        vals = [v for v in d.values() if pd.notna(v)]
        if not vals:  # all NaNs
            return neutral
        return float(np.mean(vals))


    def errorFunction(self, truth: float, pred: float) -> float:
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
            - "mse"       : 1 - d ** 2
            - "acc"       : 1 if truth > 0.5 and pred > 0.5, else 0
            - "auc        : just return truth and pred for special handling later

        kwargs : optional parameters (scale, max_diff, sigma, k, ...)

        Returns
        -------
        float
            Similarity score in [0,1] (except some cases may go slightly below 0 if parameters are odd).
        """
        # apply: if truth is a dictionary, sum first
        if type(truth) == dict:
            truth = self.collapse_scores(truth)

        if type(pred) == pd.Series:
            pred = pred[0]
        
        # print(f'ERRORFUNC: Comparing {pred} and {truth}')
        d = abs(truth - pred) # low vals for d mean good predicition 
        kwargs = self.methodArgs
        returnVal = 0 # high vals mean good prediction
        match self.method:
            case "abs":
                returnVal = 1 / (1 + d)

            case "exp":
                scale = kwargs.get("scale", 1.0)
                returnVal = math.exp(-d / scale)

            case "linear":
                max_diff = kwargs.get("max_diff", 5.0)
                returnVal = max(0.0, 1 - (d / max_diff))

            case "gauss":
                sigma = kwargs.get("sigma", 1.0)
                returnVal = math.exp(-(d**2) / (2 * sigma**2))

            case "norm_mae":
                scale = kwargs.get("scale", 5.0)
                returnVal = max(0.0, 1 - d/scale)

            case "sigmoid":
                k = kwargs.get("k", 10.0)
                returnVal = 1 - (1 / (1 + math.exp(-k*(d - 0.5))))

            case "mse":
                returnVal = 1 - d ** 2

            case "acc":
                thr_truth = 1 if truth >= 0.5 else 0
                thr_pred = 1 if pred >= 0.5 else 0
                returnVal = 1.0 if thr_truth == thr_pred else 0.0

            case "auc":
                # For AUC we can’t compute per-task score directly.
                # Instead, return raw truth/pred pairs and aggregate later.
                return truth, pred
            case _:
                raise ValueError(f"Unknown similarity method: {method}")

        # print(f'ERRORFUNC: computed {returnVal}')
        return returnVal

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


    def scorePrediction(self, predictedTruth: float) -> float:
        '''
        takes a prediction and compares it to the result of the current task using the provided method
        '''
        truth = self.groundTruth.iloc[0][self.n_currentTask ]
        pred = predictedTruth.iloc[0]
        error = self.errorFunction(truth, pred) 
        # if type(truth) == dict:
        #     truth = self.collapse_scores(truth)

        # if type(pred) == pd.Series:
        #     pred = pred[0]
        
        # error = abs(truth - pred) # low vals for d mean good predicition 

        # if method == "auc":
        #     truths, preds = zip(*results)
        #     try:
        #         return [roc_auc_score(truths, preds)]
        #     except:
        #         return [0.5]  # fallback if all labels are same

        if np.isnan(error):
            raise ArithmeticError(f'Scoring truth: {truth} and pred: {pred} resulted in {error}, which is bad.')

        return error



    def evaluateModel(self, modelList: list, numOfTestStudents: int):
        '''
        takes a list of tuples with modelnames and models, evaluates each model in the simulation and plots 
        the resulting performance over time. Use useRandomStudents = True, if every model should get another, random studentPool
        '''

        self.prepareTheSimulation(numOfTestStudents, bucket = self.bucket)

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
                    print(f'\n{name}: Working on Step {stp} of Student {n_std}:')#  {self.groundTruth}')#  {self.groundTruth.index.values.astype(int)[0]}')
                   
                    present = self.getCurrentResults()
                    # print(f" Current Task: {self.n_currentTask } with KEs: { self.groundTruth.iloc[0][self.n_currentTask ]}")
                    prediction = model.predict(present, self.groundTruth.columns[self.n_currentTask]) # give the model the present values and the current task name

                    # score the predictions, give out error for the current task
                    error = self.scorePrediction(prediction)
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
        return model_names, results_every_model

        # Plot all result lists in one figure
        # plt.figure(figsize=(10, 6))  # Adjust size as needed

        # for i, res in enumerate(results_every_model):
        #     print(res)
        #     series = pd.Series(res)
        #     # Rolling mean with window=5
        #     smoothed = series.rolling(window=5, min_periods=1).mean()
        #     cumulative = series.expanding().mean()
        #     plt.plot(cumulative, label=model_names[i] if i < len(model_names) else f'Model {i+1}')

        # plt.xlabel('Anzahl der bearbeiteten Aufgaben') 
        # plt.ylabel('Genauigkeit der Vorhersage')
        # plt.title('Model Results Comparison')
        # plt.legend()
        # plt.grid(True)
        # plt.tight_layout()

        # # save the fig or plot it inline
        # # plt.savefig("Plot_Simulation.png")
        # plt.show()

    def evaluateModelAUC(self, modelList: list, numOfTestStudents: int):

        self.prepareTheSimulation(numOfTestStudents, bucket=self.bucket)

        results = []

        for name, model in modelList:
            print(f"\nEvaluating {name} for AUC computation...")
            # Store predictions per KE
            ke_truths = {}
            ke_preds = {}

            for n_std in range(numOfTestStudents):
                self.loadGroundTruth()
                self.reset()

                for stp in range(len(self.groundTruth.columns)):
                    current_task = self.groundTruth.columns[self.n_currentTask]
                    present = self.getCurrentResults()
                    prediction = model.predict(present, current_task)
                    # print(f"CURRENT GT: {self.groundTruth}")
                    truth = self.groundTruth.iloc[0].iloc[self.n_currentTask]
                    # print(f"PREDICTION VALUE: f{prediction}")
                    # print(f"TRUTH VALUE: f{truth}")
                    # collapse KE scores
                    if isinstance(truth, dict):
                        for ke, val in truth.items():
                            if np.isnan(val): 
                                continue
                            if ke not in ke_truths:
                                ke_truths[ke] = []
                                ke_preds[ke] = []
                            ke_truths[ke].append(val)
                            ke_preds[ke].append(float(prediction.iloc[0]))

                    else:
                        # fallback if no KE structure
                        ke_truths.setdefault("global", []).append(float(truth))
                        ke_preds.setdefault("global", []).append(float(prediction.iloc[0]))

                    self.step()

            # ---- Compute per-KE AUCs ----
            ke_aucs = {}
            for ke in ke_truths:
                y_true = np.array(ke_truths[ke])
                y_true_binary = (y_true >= 0.5).astype(int)
                y_pred = np.array(ke_preds[ke])

                # Check both classes exist
                if len(set(np.round(y_true))) > 1:
                    try:
                        auc = roc_auc_score(y_true, y_pred)
                    except ValueError:
                        auc = np.nan
                else:
                    auc = np.nan

                ke_aucs[ke] = auc

            # Average across all KEs (ignoring NaNs)
            mean_auc = np.nanmean(list(ke_aucs.values()))
            print(f"→ {name}: mean AUC = {mean_auc:.3f}")

            results.append({
                "model": name,
                "mean_auc": mean_auc,
                "per_ke_auc": ke_aucs
            })

        return pd.DataFrame(results)

# the testModel just gives out predictions of one for every task provided
class identityModel:
    def __init__(self, lenOfDataset):
        self.len = lenOfDataset

    def predict(self, present, currentTask):
        return  pd.DataFrame([0])
class diceThrow:
    def __init__(self, lenOfDataset):
        self.len = lenOfDataset

    def predict(self, present, currentTask):
        return  pd.DataFrame([random.uniform(0,1)])

class coinFlip:
    def __init__(self, lenOfDataset):
        self.len = lenOfDataset

    def predict(self, present, currentTask):
        return  pd.DataFrame([random.randint(0,1)])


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
    
    mdl1 = models.newJaccardModel(lenOfDataset, blendingRatio = 0.5)
    mdl1.prep()

    mdl2 = diceThrow(lenOfDataset)
    mdl3 = identityModel(lenOfDataset)

    sim1 = TestSimulation(pdf, bucket = "long", method = "gauss", sigma = 1.0)
    sim2 = TestSimulation(pdf, bucket = "complete", method = "mse", sigma = 1.0)
    sim3 = TestSimulation(pdf, bucket = "complete", method = "acc", sigma = 1.0)

    sim1.evaluateModel([
        ('Jaccard 0.5', mdl1)
    ],2)    
    # sim1.evaluateModel([
    #     ('Jaccard 0.5', mdl1),
    #     ('Dice Throw', mdl2),
    #     ('Identity', mdl3),
    # ],2)
    # sim2.evaluateModel([
    #     ('Jaccard 0.5', mdl1),
    #     ('Dice Throw', mdl2),
    #     ('Identity', mdl3),
    # ],2)
    # sim3.evaluateModel([
    #     ('Jaccard 0.5', mdl1),
    #     ('Dice Throw', mdl2),
    #     ('Identity', mdl3),
    # ],2)
    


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