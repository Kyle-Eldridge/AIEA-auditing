from a3c.cnn import CNN as A3C_CNN
from a3c.a3c import A3C
from dqn.cnn import CNN as DQN_CNN
from dqn.dqn import DQN
import gymnasium as gym
import csv
import cv2
import os
import torch
from threading import Lock, Thread

def get_env():
    return gym.make("CarRacing-v3", continuous=False)
def preprocessor(x):
    return torch.from_numpy(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) / 255).float()

models = []
csvLock = Lock()
writer = None
def log_reward(index, step, episode, timestamp, reward):
    result = [step, episode, timestamp] + [None] * len(models)
    result[index + 3] = reward
    with csvLock:
        writer.writerow(result)
        writer.flush()


def new_dqn(model_index, learning_rate=1e-4, epsilon=0.1, gamma=0.98, memory_size=20000, n_step=5, batch_size=64):
    fileName = f"model{model_index}.pth"
    env = get_env()
    nn = DQN_CNN((4, 96, 96), env.action_space.n)
    model = DQN(env, nn, preprocessor=preprocessor, learning_rate=learning_rate, epsilon=epsilon, gamma=gamma, memory_size=memory_size, n_step=n_step, batch_size=batch_size, reward_logger=lambda step, episode, timestamp, reward: log_reward(model_index, step, episode, timestamp, reward), fileName=fileName)
    if os.path.exists(fileName):
        model.load()
    models.append(model)

def new_a3c(model_index, num_threads=8, learning_rate=1e-4, gamma=0.98, t_max=5, value_loss_coef=0.5, entropy_coef=0.01, frame_skip=2, save_frequency=1000):
    fileName = f"model{model_index}.pth"
    env = get_env()
    nn = A3C_CNN((4, 96, 96), env.action_space.n)
    model = A3C(get_env, nn, preprocessor=preprocessor, num_threads=num_threads, learning_rate=learning_rate, gamma=gamma, t_max=t_max, value_loss_coef=value_loss_coef, entropy_coef=entropy_coef, frame_skip=frame_skip, save_frequency=save_frequency, reward_logger=lambda step, episode, timestamp, reward: log_reward(model_index, step, episode, timestamp, reward), file=fileName)
    if os.path.exists(fileName):
        model.load()
    models.append(model)
    env.close()

def learning_rate_schedule_1(step):
    step = min(step, 2000000)
    return 10 ** (-3 - step / 2000000)
def epsilon_schedule(step):
    step = min(step, 2000000)
    return 1 - step / 2000000 * 0.99
def learning_rate_schedule_2(step):
    step = min(step, 3000000)
    return 10 ** (-4 - step / 3000000)

def create_models():
    new_dqn(0, learning_rate=learning_rate_schedule_1, epsilon=epsilon_schedule, n_step=5)
    new_dqn(1, learning_rate=learning_rate_schedule_2, epsilon=epsilon_schedule, n_step=5)
    new_dqn(2, learning_rate=learning_rate_schedule_1, epsilon=epsilon_schedule, n_step=10)
    new_dqn(3, learning_rate=learning_rate_schedule_2, epsilon=epsilon_schedule, n_step=10)
    new_dqn(4, learning_rate=learning_rate_schedule_1, epsilon=epsilon_schedule, n_step=3)
    new_dqn(5, learning_rate=learning_rate_schedule_2, epsilon=epsilon_schedule, n_step=3)
    new_dqn(6, learning_rate=learning_rate_schedule_1, epsilon=epsilon_schedule, n_step=1)
    new_dqn(7, learning_rate=learning_rate_schedule_2, epsilon=epsilon_schedule, n_step=1)

    new_a3c(8, num_threads=4, learning_rate=1e-4, frame_skip=2, gamma=0.98**2)
    new_a3c(9, num_threads=4, learning_rate=1e-5, frame_skip=2, gamma=0.98**2)
    new_a3c(10, num_threads=4, learning_rate=1e-4, frame_skip=1, gamma=0.98)
    new_a3c(11, num_threads=4, learning_rate=1e-5, frame_skip=1, gamma=0.98)
    new_a3c(12, num_threads=4, learning_rate=1e-4, frame_skip=4, gamma=0.98**4)
    new_a3c(13, num_threads=4, learning_rate=1e-5, frame_skip=4, gamma=0.98**4)
    new_a3c(14, num_threads=1, learning_rate=1e-4, frame_skip=2, gamma=0.98**2)
    new_a3c(15, num_threads=1, learning_rate=1e-5, frame_skip=2, gamma=0.98**2)
    new_a3c(16, num_threads=1, learning_rate=1e-4, frame_skip=1, gamma=0.98)
    new_a3c(17, num_threads=1, learning_rate=1e-5, frame_skip=1, gamma=0.98)
    new_a3c(18, num_threads=1, learning_rate=1e-4, frame_skip=4, gamma=0.98**4)
    new_a3c(19, num_threads=1, learning_rate=1e-5, frame_skip=4, gamma=0.98**4)

if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    create_models()
    if not os.path.exists("rewards.csv"):
        with open("rewards.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Step", "Episode", "Timestamp"] + [f"{models[i].__class__.__name__}{i}" for i in range(len(models))])
    threads = [Thread(target=model.learn, args=(10000000,)) for model in models]
    with open("rewards.csv", "a", newline="") as file:
        writer = csv.writer(file)
        for thread in threads:
            thread.start()
        while True:
            try:
                for thread in threads:
                    thread.join()
                break
            except KeyboardInterrupt:
                for model in models:
                    model.stop()
        writer.flush()
        writer.close()
        print()
