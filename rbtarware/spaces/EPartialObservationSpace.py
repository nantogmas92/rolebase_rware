import numpy as np
from gymnasium import spaces
from typing import List, Set

from rbtarware.definitions import Action, AgentType, CollisionLayers
from rbtarware.spaces.MultiAgentBaseObservationSpace import (
    MultiAgentBaseObservationSpace, _VectorWriter)

class EPartialObservationSpace(MultiAgentBaseObservationSpace):
    """Extended partial observation space for heterogeneous agents"""

    def __init__(self, num_agvs, num_pickers, grid_size, shelf_locations,
                 normalised_coordinates=False, num_charging_stations=3,
                 num_capabilities=3, max_concurrent_orders=3, agv_load_capacity=2):

        super(EPartialObservationSpace, self).__init__(
            num_agvs, num_pickers, grid_size, shelf_locations,
            0,  # msg_bits not used
            normalised_coordinates
        )

        self.num_charging_stations = num_charging_stations
        self.num_capabilities = num_capabilities
        self.max_concurrent_orders = max_concurrent_orders
        self.agv_load_capacity = agv_load_capacity

        self._define_obs_length_agvs()
        self._define_obs_length_pickers()

        self.agv_obs_lengths = [self._obs_length_agvs for _ in range(self.num_agvs)]
        self.picker_obs_lengths = [self._obs_length_pickers for _ in range(self.num_pickers)]

        # Cache for observations
        self._current_agvs_agents_info = []
        self._current_pickers_agents_info = []
        self._current_shelves_info = []
        self._current_charging_info = []
        self._current_orders_info = []

        # Define observation spaces
        ma_spaces = []
        for obs_length in self.agv_obs_lengths + self.picker_obs_lengths:
            ma_spaces += [
                spaces.Box(
                    low=-float("inf"),
                    high=float("inf"),
                    shape=(obs_length,),
                    dtype=np.float32,
                )
            ]

        self.ma_spaces = spaces.Tuple(tuple(ma_spaces))

    def _define_obs_length_agvs(self):
        """Define AGV observation length"""

        location_space = spaces.Box(low=0.0, high=max(self.grid_size),
                                    shape=(2,), dtype=np.float32)

        # AGV sees all agent information
        self.agvs_obs_bits_for_agvs = (
                                          3 +  # carrying, requested, toggle_load
                                          spaces.flatdim(location_space) * 2 +  # position and target
                                          1 +  # battery
                                          1 +  # shelves carrying normalized
                                          self.agv_load_capacity +  # carried shelf capabilities
                                          1  # is_charging
                                      ) * self.num_agvs

        self.agvs_obs_bits_for_pickers = (
                                             spaces.flatdim(location_space) * 2 +  # position and target
                                             1 +  # battery
                                             self.num_capabilities +  # capabilities
                                             1  # is_charging
                                         ) * self.num_pickers

        # Shelves, charging stations, and orders
        self.agvs_obs_bits_per_shelf = 4 * self.shelf_locations
        self.agvs_obs_bits_for_charging = 4 * self.num_charging_stations
        self.agvs_obs_bits_for_orders = 5 * self.max_concurrent_orders

        self._obs_length_agvs = (
            self.agvs_obs_bits_for_agvs +
            self.agvs_obs_bits_for_pickers +
            self.agvs_obs_bits_per_shelf +
            self.agvs_obs_bits_for_charging +
            self.agvs_obs_bits_for_orders
        )

    def _define_obs_length_pickers(self):
        """Define Picker observation length"""

        location_space = spaces.Box(low=0.0, high=max(self.grid_size),
                                    shape=(2,), dtype=np.float32)

        # Pickers see AGV information relevant for cooperation
        self.pickers_obs_bits_for_agvs = (
                                             3 +  # carrying, requested, toggle_load
                                             spaces.flatdim(location_space) * 2 +  # position and target
                                             1 +  # battery
                                             1 +  # shelves carrying normalized
                                             1  # is_charging
                                         ) * self.num_agvs

        self.pickers_obs_bits_for_pickers = (
                                                spaces.flatdim(location_space) * 2 +  # position and target
                                                1 +  # battery
                                                self.num_capabilities +  # capabilities
                                                1  # is_charging
                                            ) * self.num_pickers

        # Pickers don't need full shelf info, just nearby
        self.pickers_obs_bits_for_charging = 4 * self.num_charging_stations

        self._obs_length_pickers = (
            self.pickers_obs_bits_for_agvs +
            self.pickers_obs_bits_for_pickers +
            self.pickers_obs_bits_for_charging
        )

    def extract_environment_info(self, environment):
        """Extract environment information for both agent types"""

        self._current_agvs_agents_info = []
        self._current_pickers_agents_info = []
        self._current_shelves_info = []
        self._current_charging_info = []
        self._current_orders_info = []

        # Extract agent information (similar to global observation)
        for agent in environment.agents:
            agvs_agent_info = []
            pickers_agent_info = []

            # Different information visible to different agent types
            if agent.type == AgentType.AGV:
                # Full AGV information for AGVs
                if agent.carrying_shelves:
                    pickers_agent_info.extend([1, int(agent.carrying_shelves[0] in environment.request_queue)])
                else:
                    pickers_agent_info.extend([0, 0])
                pickers_agent_info.extend([agent.req_action == Action.TOGGLE_LOAD])

            # Common position information
            agvs_agent_info.extend(self.process_coordinates((agent.y, agent.x), environment))
            pickers_agent_info.extend(self.process_coordinates((agent.y, agent.x), environment))

            # Target information
            if agent.target:
                target_coords = self.process_coordinates(
                    environment.action_id_to_coords_map[agent.target], environment)
                agvs_agent_info.extend(target_coords)
                pickers_agent_info.extend(target_coords)
            else:
                agvs_agent_info.extend([0, 0])
                pickers_agent_info.extend([0, 0])

            # Extended features
            battery_norm = agent.battery / 100.0
            agvs_agent_info.append(battery_norm)
            pickers_agent_info.append(battery_norm)

            if agent.type == AgentType.AGV:
                # AGV-specific extended features
                agvs_agent_info.append(len(agent.carrying_shelves) / agent.load_capacity
                                       if agent.load_capacity > 0 else 0)

                # Carried shelf capabilities
                carried_caps = [0] * self.agv_load_capacity
                for i, shelf in enumerate(agent.carrying_shelves[:self.agv_load_capacity]):
                    carried_caps[i] = shelf.required_capability / self.num_capabilities
                agvs_agent_info.extend(carried_caps)

                # Simplified info for pickers
                pickers_agent_info.append(len(agent.carrying_shelves) / agent.load_capacity
                                          if agent.load_capacity > 0 else 0)

            elif agent.type == AgentType.PICKER:
                # Picker capabilities
                caps_vector = [0] * self.num_capabilities
                for cap in agent.capabilities:
                    if cap < self.num_capabilities:
                        caps_vector[cap] = 1
                pickers_agent_info.extend(caps_vector)

            # Charging status
            agvs_agent_info.append(float(agent.is_charging))
            pickers_agent_info.append(float(agent.is_charging))

            self._current_agvs_agents_info.append(agvs_agent_info)
            self._current_pickers_agents_info.append(pickers_agent_info)

        # Extract shelf information (for AGVs)
        for group in environment.rack_groups:
            for (x, y) in group:
                shelf_id = environment.grid[CollisionLayers.SHELVES, x, y]
                if shelf_id != 0:
                    shelf = environment.shelfs[shelf_id - 1]
                    self._current_shelves_info.extend([
                        1.0,
                        int(shelf in environment.request_queue),
                        shelf.required_capability / self.num_capabilities,
                        int(shelf.in_order is not None)
                    ])
                else:
                    self._current_shelves_info.extend([0, 0, 0, 0])

        # Extract charging station information
        for station in environment.charging_stations:
            station_info = []
            station_info.extend(self.process_coordinates((station.y, station.x), environment))
            station_info.append(float(station.occupied))
            station_info.append(station.charging_agent.id / self.num_agents
                                if station.charging_agent else 0)
            self._current_charging_info.extend(station_info)

        # Extract order information (for AGVs)
        for i in range(self.max_concurrent_orders):
            if i < len(environment.orders):
                order = environment.orders[i]
                order_info = [
                    1.0,
                    order.status.value / 2.0,
                    order.completion_rate,
                    len(order.items) / 10.0,
                    order.items_remaining / 10.0
                ]
            else:
                order_info = [0, 0, 0, 0, 0]
            self._current_orders_info.extend(order_info)

    def observation(self, agent):
        """Generate observation based on agent type"""

        obs = _VectorWriter(self.ma_spaces[agent.id - 1].shape[0])

        if agent.type == AgentType.AGV:
            # AGVs see full information
            obs.write(self._current_pickers_agents_info[agent.id - 1])

            # Other AGVs
            for agent_id, agent_info in enumerate(self._current_agvs_agents_info):
                if agent_id != agent.id - 1:
                    obs.write(agent_info)

            # Environment information
            obs.write(self._current_shelves_info)
            obs.write(self._current_charging_info)
            obs.write(self._current_orders_info)

        else:  # Picker
            # Pickers see limited information
            obs.write(self._current_pickers_agents_info[agent.id - 1])

            # Other pickers
            for agent_id, agent_info in enumerate(self._current_pickers_agents_info):
                if agent_id != agent.id - 1 and agent_id >= self.num_agvs:
                    obs.write(agent_info)

            # AGV information (for cooperation)
            for agv_info in self._current_pickers_agents_info[:self.num_agvs]:
                obs.write(agv_info)

            # Charging stations only
            obs.write(self._current_charging_info)

        return obs.vector
