from openreward.environments import Server
from control_eval import ControlEval

if __name__ == "__main__":
    Server([ControlEval]).run()
