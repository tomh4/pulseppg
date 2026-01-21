import joblib
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn, optim
from pulseppg.eval.Base_Eval import Base_EvalClass
from pulseppg.utils.utils import printlog
from torch.utils.tensorboard import SummaryWriter
import os
from tqdm import tqdm
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, precision_score, recall_score


class Model(Base_EvalClass):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # embedding_dim depends on your net_config (usually 512 or 1024 for ResNet1D)
        embedding_dim = 512
        num_classes = len(np.unique(np.concatenate([self.train_labels, self.val_labels, self.test_labels])))
        printlog(f"Num Classes: {num_classes}", self.run_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "mps")
        # Defining a deeper MLP classifier head
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes)
        ).to(self.device)

    def setup_eval(self, **kwargs):
        super().setup_eval(**kwargs)
        # Freeze the foundation model backbone
        for param in self.trained_net.parameters():
            param.requires_grad = False
        self.trained_net.eval()

    def setup_dataloader(self, data_config, X, y, train):
        # Convert to tensor only if they are numpy arrays
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X).float()
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(y).long()
            
        dataset = TensorDataset(X.float(), y.long())
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=train,
            drop_last=train
        )

    def fit(self):
        printlog(f"Begin Training Torch Classifier {self.model_file}", self.run_dir)
        writer = SummaryWriter(log_dir=os.path.join(self.run_dir, "tb"))

        # 1. Pre-extract embeddings for both train and val (like linear_probe)
        num_train = self.train_data.shape[0]
        X_all = torch.concatenate((self.train_data, self.val_data))
        y_all = np.concatenate((self.train_labels, self.val_labels))

        X_emb_list = []
        batch_size = 128
        self.trained_net.eval()
        with torch.no_grad():
            for i in tqdm(range(0, X_all.shape[0], batch_size), desc="Extracting embeddings"):
                batch = X_all[i : i + batch_size].to(self.device)
                emb = self.trained_net(batch).cpu().detach().numpy()
                X_emb_list.append(emb)
        
        X_embeddings = np.concatenate(X_emb_list)

        # 2. Scale features
        scaler = StandardScaler()
        X_embeddings = scaler.fit_transform(X_embeddings)

        # 3. Split back into train/val for the Neural Net training loop
        X_train_emb = X_embeddings[:num_train]
        y_train = y_all[:num_train]
        X_val_emb = X_embeddings[num_train:]
        y_val = y_all[num_train:]

        train_loader = self.setup_dataloader(self.config.data_config, X_train_emb, y_train, train=True)
        val_loader = self.setup_dataloader(self.config.data_config, X_val_emb, y_val, train=False)

        # 4. Standard NN training loop
        optimizer = optim.Adam(self.classifier.parameters(), lr=self.config.lr)
        criterion = nn.CrossEntropyLoss().to(self.device)
        
        best_f1 = 0
        for epoch in range(self.config.epochs):
            self.classifier.train()
            total_loss = 0
            for X, y in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
                optimizer.zero_grad()
                outputs = self.classifier(X.to(self.device))
                loss = criterion(outputs, y.to(self.device))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # Validation
            val_metrics = self._evaluate_embeddings(val_loader)
            writer.add_scalar("Loss/Train", total_loss/len(train_loader), epoch)
            writer.add_scalar("F1/Val", val_metrics['F1'], epoch)

            if val_metrics['F1'] > best_f1:
                best_f1 = val_metrics['F1']
                torch.save({
                    'classifier': self.classifier.state_dict(),
                    'trained_net': self.trained_net.state_dict()
                }, f"{self.run_dir}/checkpoint_best.pkl")
        
        printlog(f"Finished Training {self.model_file}. Best F1: {best_f1:.4f}", self.run_dir)

        joblib.dump(self.classifier, f"{self.run_dir}/checkpoint_cv_best.joblib")
        joblib.dump(scaler, f"{self.run_dir}/checkpoint_scaler_best.joblib")
    def _evaluate_embeddings(self, loader):
        """Helper to evaluate when the loader already provides embeddings."""
        self.classifier.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for X, y in loader:
                X = X.to(self.device).float()
                logits = self.classifier(X)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.numpy())
        
        return {
            "F1": f1_score(all_labels, all_preds, average="macro"),
            "Acc": accuracy_score(all_labels, all_preds)
        }

    def load(self):
        state_dict = torch.load(
            f"{self.run_dir}/checkpoint_best.pkl", map_location=self.device
        )

        print(self.trained_net.load_state_dict(state_dict["trained_net"]))
        self.classifier = joblib.load(f"{self.run_dir}/checkpoint_cv_best.joblib")
        self.scaler = joblib.load(f"{self.run_dir}/checkpoint_scaler_best.joblib")

        printlog(f"Reloading {self.model_file} Model's CV", self.run_dir)

    def test(self):
        printlog(f"Loading Best From Training", self.run_dir)
        self.load()

        writer = SummaryWriter(log_dir=os.path.join(self.run_dir, "tb"))

        X_test = torch.Tensor(self.test_data)
        y_test = self.test_labels

        self.trained_net.eval()
        X_test_temp = []
        batch_size = 128  # X_test.shape[0]
        self.trained_net.eval()
        with torch.no_grad():
            for i in tqdm(range(0, X_test.shape[0], batch_size)):
                X_test_temp.append(
                    self.trained_net(X_test[i : i + batch_size].to(self.device))
                    .cpu()
                    .detach()
                    .numpy()
                )
        X_test = np.concatenate(X_test_temp)

        X_test = self.scaler.transform(X_test)
        y_pred = self.classifier(torch.from_numpy(X_test).float().to(self.device))
        y_pred = torch.argmax(y_pred, dim=1).cpu().numpy()


        # Calculate total metrics
        total_f1 = f1_score(y_true=y_test, y_pred=y_pred, average="macro")
        total_auprc = 0 #average_precision_score(y_true=y_test, y_score=total_probs, average="macro")
        total_auroc = 0 #oc_auc_score(y_true=y_test, y_score=total_probs, average="macro", multi_class='ovo')
        total_precision = precision_score(y_true=y_test, y_pred=y_pred, average="macro")
        total_recall = recall_score(y_true=y_test, y_pred=y_pred, average="macro")
        total_acc = accuracy_score(y_true=y_test, y_pred=y_pred)

        # Build the printout string
        printoutstring = f"F1/Test={total_f1:5f}\n"
        writer.add_scalar('F1/Test', total_f1, 0)

        printoutstring += f"Acc/Test={total_acc:5f}\n"
        writer.add_scalar('Acc/Test', total_acc, 0)

        printoutstring += f"Precision/Test={total_precision:5f}\n"
        writer.add_scalar('Precision/Test', total_precision, 0)

        printoutstring += f"Recall/Test={total_recall:5f}\n"
        writer.add_scalar('Recall/Test', total_recall, 0)

        printoutstring += f"AUPRC/Test={total_auprc:5f}\n"
        writer.add_scalar('AUPRC/Test', total_auprc, 0)

        printoutstring += f"AUROC/Test={total_auroc:5f}\n"
        writer.add_scalar('AUROC/Test', total_auroc, 0)

        # Log the metrics
        printlog(printoutstring, self.run_dir)

        # Return metrics as a dictionary
        return {
            "F1": total_f1,
            "Acc": total_acc,
            "Precision": total_precision,
            "Recall": total_recall,
            "AUPRC": total_auprc,
            "AUROC": total_auroc,
        }