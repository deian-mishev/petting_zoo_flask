import os
from dotenv import load_dotenv
import eventlet

load_dotenv()

FLASK_KEY = os.getenv("FLASK_KEY")
FLASK_RUN_PORT= os.getenv("FLASK_RUN_PORT")
AGENT_VID_HEIGHT = os.getenv("AGENT_VID_HEIGHT")
AGENT_VID_WIDTH = os.getenv("AGENT_VID_WIDTH")

ATTARI_PRO_MODEL = os.getenv("ATTARI_PRO_MODEL")
ATTARI_PRO_WEIGHTS_PATH = os.getenv("ATTARI_PRO_WEIGHTS_PATH")
ATTARI_PRO_LOCK = eventlet.semaphore.Semaphore()

SEED = 0                        # seed for the pseudo-random number generator.
MINIBATCH_SIZE = 128            # mini-batch size.
TRANSITIONS_PER_UPDATE = 64
MAX_UPDATES_PER_PLAYER = 50
TAU = 1e-3                      # soft update parameter.
GAMMA = 0.997                   # discount factor
ALPHA = 1e-3                    # learning rate
MEMORY_SIZE = 10_000            # size of memory buffer
EPSILON = 1.0             # initial rate of random modle choices
_epsilon_override = os.getenv("EPSILON_OVERRIDE", "").strip()
EPSILON_OVERRIDE = float(_epsilon_override) if _epsilon_override else None
if EPSILON_OVERRIDE is not None and not 0 <= EPSILON_OVERRIDE <= 1:
    raise ValueError("EPSILON_OVERRIDE must be between 0 and 1")
E_DECAY = 0.995           # epsilon multiplier after a successful checkpoint save.
E_GROW = 1.001            # e-grow rate for the e-greedy policy.
E_MIN = 0.01              # minimum ε value for the e-greedy policy.
E_MAX = 1.0               # max ε value for the e-greedy policy.

INACTIVITY_TO = float(os.getenv("INACTIVITY_TO", "-1"))  # reward for zero-reward steps
REWARD_POS_FACTOR = 5     # positive reward multiplication factor
REWARD_NEG_FACTO = 3      # negative reward multiplication factor

INPUT_TIMEOUT = 0.007