from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import matplotlib.pyplot as plt
from autograd.modules.base import Module
from autograd.optimization.optimizer import Optimizer
from tqdm import tqdm


class LoopedBuffer:
    def __init__(self, x : Sequence[Any]):
        self.x = x
        self.index = 0

    def __iter__(self) -> "LoopedBuffer":
        return self

    def __len__(self) -> int:
        return len(self.x)

    def __next__(self) -> Any:
        if self.index >= len(self.x):
            self.index = 0
        result = self.x[self.index]
        self.index += 1
        return result

@dataclass
class Batch:
    index: int
    x: np.ndarray
    y: np.ndarray

@dataclass
class IterationResult:
    epoch: int
    batch_index: int
    train_loss: float
    test_loss: Optional[float] = None

class Trainer:
    def __init__(
        self,
        module: Module,
        optimizer: Optimizer,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
        batch_size: int,
        x_name: str = "x",
        y_name: str = "y"
    ):
        self.module = module
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.x_name = x_name
        self.y_name = y_name
        self.train_x = x_train
        self.train_y = y_train
        self.test_x = x_test
        self.test_y = y_test
        self.train_batches = self._create_train_batches()
        self.epoch = 0
        self.iteration_results: List[IterationResult] = []

    def _create_train_batches(self) -> LoopedBuffer:
        batches = []
        for i in range(0, len(self.train_x), self.batch_size):
            batches.append(Batch(i, self.train_x[i:i+self.batch_size], self.train_y[i:i+self.batch_size]))
        return LoopedBuffer(batches)

    def next_batch(self) -> Batch:
        return next(self.train_batches)

    def _loss(self, x: np.ndarray, y: np.ndarray) -> float:
        return float(self.optimizer.forward({self.x_name: x, self.y_name: y}))

    def evaluate_test_loss(self) -> float:
        return self._loss(self.test_x, self.test_y)

    def run_iteration(self) -> IterationResult:
        batch = self.next_batch()
        train_loss = self._loss(batch.x, batch.y)
        self.optimizer.step()
        return IterationResult(
            epoch=self.epoch,
            batch_index=batch.index,
            train_loss=train_loss
        )

    def _test_losses(self) -> List[Tuple[int, float]]:
        return [
            (iteration, result.test_loss)
            for iteration, result in enumerate(self.iteration_results)
            if result.test_loss is not None
        ]

    def plot_results(self) -> None:
        plt.plot([result.train_loss for result in self.iteration_results], label="train")
        test_losses = self._test_losses()
        if test_losses:
            iterations, losses = zip(*test_losses)
            plt.plot(iterations, losses, label="test", marker="o")
        plt.xlabel("iteration")
        plt.ylabel("loss")
        plt.legend()
        plt.show()

    def _format_loss(self, loss: Optional[float]) -> str:
        if loss is None:
            return "-"
        return f"{loss:.4f}"

    def _progress_metrics(self, final_epoch: int, batch_number: int) -> Dict[str, str]:
        result = self.iteration_results[-1]
        epoch_results = self.iteration_results[-(batch_number + 1):]
        epoch_train_loss = np.mean([epoch_result.train_loss for epoch_result in epoch_results])
        test_losses = [loss for _, loss in self._test_losses()]
        latest_test_loss = test_losses[-1] if test_losses else None
        best_test_loss = min(test_losses) if test_losses else None
        return {
            "epoch": f"{self.epoch + 1}/{final_epoch}",
            "train_loss": self._format_loss(result.train_loss),
            "epoch_train_loss": self._format_loss(epoch_train_loss),
            "test_loss": self._format_loss(latest_test_loss),
            "best_test_loss": self._format_loss(best_test_loss),
            "lr": f"{self.optimizer.learning_rate:.2g}",
        }

    def run(self, n_epochs: int) -> None:
        n_batches = len(self.train_batches)
        final_epoch = self.epoch + n_epochs
        with tqdm(total=n_epochs * n_batches, unit="batch") as progress:
            for _ in range(n_epochs):
                for batch_number in range(n_batches):
                    result = self.run_iteration()
                    if batch_number == n_batches - 1:
                        result.test_loss = self.evaluate_test_loss()
                    self.iteration_results.append(result)
                    progress.set_postfix(self._progress_metrics(final_epoch, batch_number))
                    progress.update()
                self.epoch += 1
