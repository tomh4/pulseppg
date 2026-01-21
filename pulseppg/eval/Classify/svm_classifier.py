import joblib
import torch
import os
from tqdm import tqdm
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from pulseppg.eval.Base_Eval import Base_EvalClass
from pulseppg.utils.utils import printlog


class Model(Base_EvalClass):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.grid_search = None
        self.scaler = None

    def setup_eval(self, **kwargs):
        super().setup_eval(**kwargs)
        # Freeze the foundation model backbone
        for param in self.trained_net.parameters():
            param.requires_grad = False
        self.trained_net.to(self.device)
        self.trained_net.eval()

    def setup_dataloader(self, data_config, X, y, train):
        """
        SVMs don't use DataLoaders for training, but we implement this 
        to satisfy the Base_EvalClass interface if needed.
        """
        pass

    def fit(self):
        printlog(f"Begin Training SVM Classifier {self.model_file}", self.run_dir)

        # 1. Pre-extract embeddings for both train and val (consistent with linear_probe)
        X_all = torch.concatenate((torch.Tensor(self.train_data), torch.Tensor(self.val_data)))
        y_all = np.concatenate((self.train_labels, self.val_labels))

        X_emb_list = []
        batch_size = 128
        self.trained_net.eval()

        with torch.no_grad():
            for i in tqdm(range(0, X_all.shape[0], batch_size), desc="Extracting embeddings"):
                batch = X_all[i: i + batch_size].to(self.device).float()
                emb = self.trained_net(batch).cpu().detach().numpy()
                X_emb_list.append(emb)

        X_embeddings = np.concatenate(X_emb_list)

        # 2. Scale features
        self.scaler = StandardScaler()
        X_embeddings = self.scaler.fit_transform(X_embeddings)

        # 3. SVM Grid Search
        # We use a smaller grid than NN because SVM training can be slow on large datasets
        param_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto']
        }

        estimator = SVC(probability=True, random_state=42)

        self.grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=4,
            scoring='f1_macro',
            verbose=self.config.verbose,
            n_jobs=self.config.num_threads)

        printlog(f"Fitting SVM grid search...", self.run_dir)
        self.grid_search.fit(X_embeddings, y_all)

        printlog(f"Best Params: {self.grid_search.best_params_}", self.run_dir)
        printlog(f"Best Val F1: {self.grid_search.best_score_:.4f}", self.run_dir)

        # 4. Save artifacts
        joblib.dump(self.grid_search, f"{self.run_dir}/checkpoint_cv_best.joblib")
        joblib.dump(self.scaler, f"{self.run_dir}/checkpoint_scaler_best.joblib")

        # Save state dict of backbone to remain compatible with loader
        state_dict = {"trained_net": self.trained_net.state_dict()}
        torch.save(state_dict, f"{self.run_dir}/checkpoint_best.pkl")

    def load(self):
        state_dict = torch.load(
            f"{self.run_dir}/checkpoint_best.pkl", map_location=self.device
        )
        self.trained_net.load_state_dict(state_dict["trained_net"])
        self.grid_search = joblib.load(f"{self.run_dir}/checkpoint_cv_best.joblib")
        self.scaler = joblib.load(f"{self.run_dir}/checkpoint_scaler_best.joblib")
        printlog(f"Reloaded SVM Model and Scaler", self.run_dir)

    def test(self):
        printlog(f"Loading Best SVM From Training", self.run_dir)
        self.load()

        X_test = torch.Tensor(self.test_data)
        y_test = self.test_labels

        # Extract test embeddings
        self.trained_net.eval()
        X_test_temp = []
        batch_size = 128
        with torch.no_grad():
            for i in tqdm(range(0, X_test.shape[0], batch_size), desc="Testing"):
                batch = X_test[i: i + batch_size].to(self.device).float()
                emb = self.trained_net(batch).cpu().detach().numpy()
                X_test_temp.append(emb)

        X_test_emb = np.concatenate(X_test_temp)
        X_test_emb = self.scaler.transform(X_test_emb)

        # Predict
        y_pred = self.grid_search.predict(X_test_emb)

        # Calculate metrics
        results = {
            "F1": f1_score(y_test, y_pred, average="macro"),
            "Acc": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average="macro"),
            "Recall": recall_score(y_test, y_pred, average="macro")
        }

        printlog(f"Test Results: F1={results['F1']:.4f}, Acc={results['Acc']:.4f}, Precision={results['Precision']:.4f}, Recall={results['Recall']:.4f}", self.run_dir)
        return results