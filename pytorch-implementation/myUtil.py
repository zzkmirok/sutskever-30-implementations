import torch
import torch.nn as nn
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