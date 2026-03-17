import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from abc import ABC, abstractmethod
from typing import Type
import copy

class BaseMetric(ABC):
    @abstractmethod
    def __call__(self, preds, y):
        pass

    @abstractmethod
    def reset(self):
        pass

    @abstractmethod
    def update(self, preds, y):
        pass

    def clone(self):
        new_obj = copy.deepcopy(self)
        new_obj.reset()
        return new_obj

class logitMetric(BaseMetric):
    def __init__(self):
        self.reset()

    def reset(self):
        self.correct = 0
        self.total = 0

    def update(self, 
               preds: torch.Tensor,
               y: torch.Tensor):
        with torch.no_grad():
            idx = preds.argmax(dim=1)
            self.correct += (idx == y).sum().item()
            self.total += y.size(0)

    def __call__(self):
        # 只有当你真正想看分的时候，才做除法
        if self.total == 0:
            return 0.0
        return self.correct / self.total


class SentimentTask:
    def __init__(self, 
                 model: nn.Module,
                 metric : BaseMetric,
                 lossFun: nn.Module,
                 optimizer_class : Type[torch.optim.Optimizer] =torch.optim.Adam, 
                 optimizer_params={'lr': 0.001},
                 ):
        self.model = model
        self.lossFun = lossFun

        self.train_metric = metric.clone()
        self.val_metric = metric.clone()
        self.test_metric = metric.clone()

        self.optimizer = optimizer_class(self.model.parameters(), **optimizer_params)

    def training_step(self, batch_in, batch_out):
        self.model.train()
        self.optimizer.zero_grad() 
        model_out = self.model(batch_in)
        loss : torch.Tensor = self.lossFun(model_out, batch_out)
        loss.backward()
        self.optimizer.step()
        # on-the-fly training accuracy
        self.train_metric.update(model_out, batch_out)
        return loss.item()
    
    def validation_step(self, batch_in, batch_out):
        self.model.eval() 
        with torch.no_grad():
            model_out = self.model(batch_in)
            loss : torch.Tensor = self.lossFun(model_out, batch_out)
            self.val_metric.update(model_out, batch_out)
            return loss.item()
    
    def get_metrics(self, is_training=True):
        metric_obj = self.train_metric if is_training else self.val_metric
        score = metric_obj() 
        return score

    def test_step(self, batch_in, batch_out):
        self.model.eval() 
        with torch.no_grad():
            model_out = self.model(batch_in)
            loss : torch.Tensor = self.lossFun(model_out, batch_out)
            self.test_metric.update(model_out, batch_out)
            return loss.item()

    def save_checkpoint(self, path):
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")


class MyTrainer:
    def __init__(self, max_epochs: int = 100):
        self.max_epochs = max_epochs

    def fit(self, 
            task : SentimentTask, 
            train_loader : DataLoader, 
            val_loader : DataLoader):
        print(f"开始训练，计划运行 {self.max_epochs} 个 Epoch...")
        
        for epoch in range(self.max_epochs):
            # 1. 每个 Epoch 开始前，重置计分器
            task.train_metric.reset()
            task.val_metric.reset()
            # Loss 和 Accurate 分开来表示
            # 2. 【训练阶段】
            total_train_loss = 0
            for batch in train_loader:
                # 假设 batch 是字典: {"x": ..., "y": ...}
                # 我们可以解包传给 task
                loss = task.training_step(batch['x'], batch['y'])
                total_train_loss += loss

            # 3. 【验证阶段】
            total_val_loss = 0
            for batch in val_loader:
                loss = task.validation_step(batch['x'], batch['y'])
                total_val_loss += loss

            # 4. 【汇报成绩】
            # 直接调用计算好的平均值
            train_acc = task.train_metric() 
            val_acc = task.val_metric()
            
            avg_train_loss = total_train_loss / len(train_loader)
            avg_val_loss = total_val_loss / len(val_loader)

            print(f"Epoch [{epoch+1}/{self.max_epochs}] "
                  f"| Train Loss: {avg_train_loss:.4f} Acc: {train_acc:.2%} "
                  f"| Val Loss: {avg_val_loss:.4f} Acc: {val_acc:.2%}")