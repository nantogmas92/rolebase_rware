import numpy as np
from gymnasium import spaces
from typing import List, Set

from rbtarware.definitions import Action, AgentType, CollisionLayers
from rbtarware.spaces.MultiAgentBaseObservationSpace import (
    MultiAgentBaseObservationSpace, _VectorWriter)


class EGlobalObservationSpace(MultiAgentBaseObservationSpace):
    """Extended observation space including charging, capabilities, orders, and load capacity"""

    def __init__(self, num_agvs, num_pickers, grid_size, shelf_locations,
                 normalised_coordinates=False, num_charging_stations=3,
                 num_capabilities=3, max_concurrent_orders=3, agv_load_capacity=2):

        super(EGlobalObservationSpace, self).__init__(
            num_agvs, num_pickers, grid_size, shelf_locations,
            0,  # msg_bits not used in extended version
            normalised_coordinates
        )

        self.num_charging_stations = num_charging_stations
        self.num_capabilities = num_capabilities
        self.max_concurrent_orders = max_concurrent_orders
        self.agv_load_capacity = agv_load_capacity

        self._define_obs_length()
        self.obs_lengths = [self.obs_length for _ in range(self.num_agents)]

        # Cache for current observation data
        self._current_agents_info = []
        self._current_shelves_info = []
        self._current_charging_info = []
        self._current_orders_info = []

        # Define observation spaces
        ma_spaces = []
        for obs_length in self.obs_lengths:
            ma_spaces += [
                spaces.Box(
                    low=-float("inf"),
                    high=float("inf"),
                    shape=(obs_length,),
                    dtype=np.float32,
                )
            ]

        self.ma_spaces = spaces.Tuple(tuple(ma_spaces))

    def _define_obs_length(self):
        """Define the observation vector length with all extended features"""

        location_space = spaces.Box(low=0.0, high=max(self.grid_size),
                                    shape=(2,), dtype=np.float32)

        # Original observation components
        self.obs_bits_for_agvs_base = (
                                          3 +  # carrying_shelf, shelf_requested, toggle_load_action
                                          spaces.flatdim(location_space) +  # agent position
                                          spaces.flatdim(location_space)  # agent target
                                      ) * self.num_agvs

        self.obs_bits_for_pickers_base = (
                                             spaces.flatdim(location_space) +  # picker position
                                             spaces.flatdim(location_space)  # picker target
                                         ) * self.num_pickers

        # Extended AGV features
        self.obs_bits_for_agvs_extended = (
                                              1 +  # battery level (normalized)
                                              1 +  # number of shelves carrying (normalized by capacity)
                                              self.agv_load_capacity +  # one-hot for each carried shelf capability
                                              1  # is_charging flag
                                          ) * self.num_agvs

        # Extended Picker features
        self.obs_bits_for_pickers_extended = (
                                                 1 +  # battery level (normalized)
                                                 self.num_capabilities +  # one-hot encoded capabilities
                                                 1  # is_charging flag
                                             ) * self.num_pickers

        # Shelf information (extended)
        self.obs_bits_per_shelf = (
                                      1 +  # shelf exists
                                      1 +  # shelf requested
                                      1 +  # shelf capability (normalized)
                                      1  # shelf in order
                                  ) * self.shelf_locations

        # Charging station information
        self.obs_bits_for_charging = (
                                         spaces.flatdim(location_space) +  # station position
                                         1 +  # occupied flag
                                         1  # agent_id at station (normalized)
                                     ) * self.num_charging_stations

        # Order information
        self.obs_bits_per_order = (
            1 +  # order exists
            1 +  # order status (normalized)
            1 +  # completion rate
            1 +  # number of items (normalized)
            1  # items remaining (normalized)
        )
        self.obs_bits_for_orders = self.obs_bits_per_order * self.max_concurrent_orders

        # Total observation length
        self.obs_length = (
            self.obs_bits_for_agvs_base +
            self.obs_bits_for_agvs_extended +
            self.obs_bits_for_pickers_base +
            self.obs_bits_for_pickers_extended +
            self.obs_bits_per_shelf +
            self.obs_bits_for_charging +
            self.obs_bits_for_orders
        )

    def extract_environment_info(self, environment):
        """Extract all relevant information from the environment"""

        self._current_agents_info = []
        self._current_shelves_info = []
        self._current_charging_info = []
        self._current_orders_info = []
        self._current_section_info = []  # e.g., one-hot for adjacency, load (requested shelves / total)


        # Extract agent information
        for agent in environment.agents:
            agent_info = []

            # Base information
            if agent.type == AgentType.AGV:
                # Carrying shelf info
                if agent.carrying_shelves:
                    agent_info.extend([1, int(agent.carrying_shelves[0] in environment.request_queue)])
                else:
                    agent_info.extend([0, 0])
                agent_info.extend([agent.req_action == Action.TOGGLE_LOAD])

            # Position
            agent_info.extend(self.process_coordinates((agent.y, agent.x), environment))

            # Target
            if agent.target:
                agent_info.extend(self.process_coordinates(
                    environment.action_id_to_coords_map[agent.target], environment))
            else:
                agent_info.extend([0, 0])

            # Extended features
            agent_info.append(agent.battery / 100.0)  # Normalized battery

            if agent.type == AgentType.AGV:
                # Number of shelves carrying (normalized)
                agent_info.append(len(agent.carrying_shelves) / agent.load_capacity
                                  if agent.load_capacity > 0 else 0)

                # Capabilities of carried shelves (one-hot)
                carried_capabilities = [0] * self.agv_load_capacity
                for i, shelf in enumerate(agent.carrying_shelves[:self.agv_load_capacity]):
                    carried_capabilities[i] = shelf.required_capability / self.num_capabilities
                agent_info.extend(carried_capabilities)

            elif agent.type == AgentType.PICKER:
                # Picker capabilities (one-hot)
                capabilities_vector = [0] * self.num_capabilities
                for cap in agent.capabilities:
                    if cap < self.num_capabilities:
                        capabilities_vector[cap] = 1
                agent_info.extend(capabilities_vector)

            # Is charging
            agent_info.append(float(agent.is_charging))

            self._current_agents_info.append(agent_info)

        # Extract shelf information
        for group in environment.rack_groups:
            for (x, y) in group:
                shelf_id = environment.grid[CollisionLayers.SHELVES, x, y]
                if shelf_id != 0:
                    shelf = environment.shelfs[shelf_id - 1]
                    self._current_shelves_info.extend([
                        1.0,  # Shelf exists
                        int(shelf in environment.request_queue),  # Requested
                        shelf.required_capability / self.num_capabilities,  # Capability (normalized)
                        int(shelf.in_order is not None)  # In order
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

        # Extract order information
        for i in range(self.max_concurrent_orders):
            if i < len(environment.orders):
                order = environment.orders[i]
                order_info = [
                    1.0,  # Order exists
                    order.status.value / 2.0,  # Status (normalized)
                    order.completion_rate,  # Completion rate
                    len(order.items) / 10.0,  # Number of items (normalized, assuming max 10)
                    order.items_remaining / 10.0  # Items remaining (normalized)
                ]
            else:
                order_info = [0, 0, 0, 0, 0]  # No order

            self._current_orders_info.extend(order_info)


    def observation(self, agent):
        """Generate observation for a specific agent"""

        obs = _VectorWriter(self.ma_spaces[agent.id - 1].shape[0])

        # Write agent's own information first
        obs.write(self._current_agents_info[agent.id - 1])

        # Write other agents' information
        for agent_id, agent_info in enumerate(self._current_agents_info):
            if agent_id != agent.id - 1:
                obs.write(agent_info)

        # Write shelf information
        obs.write(self._current_shelves_info)

        # Write charging station information
        obs.write(self._current_charging_info)

        # Write order information
        obs.write(self._current_orders_info)

        return obs.vector


