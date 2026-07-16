from .EPartialObservationSpace import EPartialObservationSpace
from .EGlobalObservationSpace import EGlobalObservationSpace
# from .MultiAgentGlobalObservationSpace import MultiAgentGlobalObservationSpace
# from .MultiAgentPartialObservationSpace import \
#     MultiAgentPartialObservationSpace

observation_map = {
    'partial': EPartialObservationSpace,
    'global': EGlobalObservationSpace
}
