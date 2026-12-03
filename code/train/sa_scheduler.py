# -*- coding: utf-8 -*-
import math
import random


class SimulatedAnnealingLRScheduler:
    """
    Epoch-level Simulated Annealing Learning Rate Scheduler.

    Dynamically adjusts the optimizer learning rate based on validation Dice
    using the Metropolis acceptance criterion to escape local optima while
    gradually cooling down over epochs.
    """

    def __init__(
        self,
        optimizer,
        initial_lr: float = 1e-3,
        min_lr: float = 1e-6,
        initial_temp: float = 1.0,
        cooling_rate: float = 0.92,
        perturb_scale: float = 0.25,
    ):
        self.optimizer = optimizer
        self.initial_lr = float(initial_lr)
        self.min_lr = float(min_lr)
        self.initial_temp = float(initial_temp)
        self.temp = float(initial_temp)
        self.cooling_rate = float(cooling_rate)
        self.perturb_scale = float(perturb_scale)

        self.best_dice = -1.0
        self.current_lr = float(initial_lr)
        self._sync_optimizer_lr()

    def _sync_optimizer_lr(self):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.current_lr

    def step(self, current_val_dice: float) -> float:
        """
        Update learning rate for the current epoch based on validation Dice.

        Args:
            current_val_dice: Validation Dice score for the current epoch.

        Returns:
            Updated learning rate.
        """
        if current_val_dice > self.best_dice:
            self.best_dice = current_val_dice
            self.current_lr = max(self.min_lr, self.current_lr * 0.96)
        else:
            delta_e = current_val_dice - self.best_dice  # <= 0
            accept_prob = math.exp(delta_e / self.temp)
            if random.random() < accept_prob:
                upper_lr = min(self.initial_lr, self.current_lr * (1.0 + self.perturb_scale))
                if upper_lr > self.current_lr:
                    self.current_lr = random.uniform(self.current_lr, upper_lr)
            else:
                self.current_lr = max(self.min_lr, self.current_lr * 0.95)

        self.temp = max(1e-4, self.temp * self.cooling_rate)
        self._sync_optimizer_lr()
        return self.current_lr

    def state_dict(self) -> dict:
        return {
            'initial_lr': self.initial_lr,
            'min_lr': self.min_lr,
            'initial_temp': self.initial_temp,
            'temp': self.temp,
            'cooling_rate': self.cooling_rate,
            'perturb_scale': self.perturb_scale,
            'best_dice': self.best_dice,
            'current_lr': self.current_lr,
        }

    def load_state_dict(self, state_dict: dict):
        self.initial_lr = state_dict['initial_lr']
        self.min_lr = state_dict['min_lr']
        self.initial_temp = state_dict['initial_temp']
        self.temp = state_dict['temp']
        self.cooling_rate = state_dict['cooling_rate']
        self.perturb_scale = state_dict['perturb_scale']
        self.best_dice = state_dict['best_dice']
        self.current_lr = state_dict['current_lr']
        self._sync_optimizer_lr()
