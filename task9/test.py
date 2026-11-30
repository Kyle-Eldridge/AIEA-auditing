from dqn.dqn import DQN
from dqn.test import test as test_dqn
from a3c.a3c import A3C
from a3c.test import test as test_a3c
import gymnasium as gym
import os
import torch
import train

def get_env():
    return gym.make("CarRacing-v3", continuous=False)

def test(file):
    print(f"\nTesting {file}:")
    index = int(file.split("model")[-1].split(".")[0])
    if isinstance(train.models[index], DQN):
        env = get_env()
        test_dqn(env, file)
        env.close()
    else:
        test_a3c(get_env, train.models[index].frame_skip, file)

if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    train.create_models()

    model_files = [f for f in os.listdir() if f.startswith("model") and f.endswith(".pth")]
    for file in model_files:
        test(file)
        best = "best_" + file
        if os.path.exists(best):
            test(best)
