"""
Extended 2D rendering of the Robotic Warehouse
environment with charging stations, capabilities, and orders
"""

import math
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import six
from gymnasium import error

from rbtarware.warehouse import AgentType, Direction


if "Apple" in sys.version:
    if "DYLD_FALLBACK_LIBRARY_PATH" in os.environ:
        os.environ["DYLD_FALLBACK_LIBRARY_PATH"] += ":/usr/lib"

try:
    import pyglet
except ImportError as e:
    raise ImportError(
        """
    Cannot import pyglet.
    HINT: you can install pyglet directly via 'pip install pyglet'.
    """
    )

try:
    from pyglet.gl import gl
except ImportError as e:
    raise ImportError(
        """
    Error occurred while running `from pyglet.gl import *`
    HINT: make sure you have OpenGL install. On Ubuntu, you can run 'apt-get install python-opengl'.
    """
    )

RAD2DEG = 57.29577951308232

# Define colors
_BLACK = (0, 0, 0)
_WHITE = (255, 255, 255)
_GREEN = (0, 255, 0)
_LIGHTORANGE = (255, 200, 0)
_RED = (255, 0, 0)
_ORANGE = (255, 165, 0)
_DARKORANGE = (255, 140, 0)
_DARKSLATEBLUE = (72, 61, 139)
_TEAL = (0, 128, 128)
_MAROON = (128, 0, 0)
_BLUE = (30, 144, 255)
_YELLOW = (255, 255, 0)
_LIGHTGREEN = (144, 238, 144)
_PURPLE = (128, 0, 128)
_PINK = (255, 192, 203)
_CYAN = (0, 255, 255)
_GRAY = (128, 128, 128)
_LIGHTGRAY = (192, 192, 192)

# Extended color scheme
_BACKGROUND_COLOR = _WHITE
_GRID_COLOR = _BLACK
_SHELF_COLOR = _DARKSLATEBLUE
_SHELF_REQ_COLOR = _TEAL
_AGENT_COLOR = _DARKORANGE
_AGENT_LOADED_COLOR = _RED
_AGENT_DIR_COLOR = _BLACK
_GOAL_COLOR = (60, 60, 60)
_CARRIER_COLOR = _MAROON
_LOADER_AGENT = _BLUE
_CHARGING_STATION_COLOR = _LIGHTGREEN
_CHARGING_STATION_OCCUPIED = _YELLOW
_LOW_BATTERY_COLOR = _ORANGE
_CRITICAL_BATTERY_COLOR = _RED
_FULL_BATTERY_COLOR = _GREEN

# Capability colors
_CAPABILITY_COLORS = [
    _BLUE,
    _PURPLE,
    _CYAN,
    _PINK,
    _MAROON,
    _TEAL,
]

# Order colors
_ORDER_COLORS = [
    (255, 100, 100),  # Light red
    (100, 255, 100),  # Light green
    (100, 100, 255),  # Light blue
    (255, 255, 100),  # Light yellow
    (255, 100, 255),  # Light magenta
    (100, 255, 255),  # Light cyan
]

_SHELF_PADDING = 2


def get_display(spec):
    """Convert a display specification into an actual Display object."""
    if spec is None:
        return None
    elif isinstance(spec, six.string_types):
        return pyglet.canvas.Display(spec)
    else:
        raise error.Error(
            f"Invalid display specification: {spec}. (Must be a string like :0 or None.)"
        )


class Viewer:
    """Extended viewer with support for new warehouse features"""

    def __init__(self, world_size):
        display = get_display(None)
        self.rows, self.cols = world_size

        self.grid_size = 30
        self.icon_size = 20

        self.width = 1 + self.cols * (self.grid_size + 1)
        self.height = 1 + self.rows * (self.grid_size + 1) + 50  # Extra space for legend
        self.window = pyglet.window.Window(
            width=self.width, height=self.height, display=display
        )
        self.window.on_close = self.window_closed_by_user
        self.isopen = True

        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

        # Font for text rendering
        self.font_name = 'Arial'
        self.small_font_size = 8
        self.legend_font_size = 10

    def close(self):
        self.window.close()

    def window_closed_by_user(self):
        self.isopen = False
        exit()

    def render(self, env, return_rgb_array=False):
        gl.glClearColor(*_BACKGROUND_COLOR, 0)
        self.window.clear()
        self.window.switch_to()
        self.window.dispatch_events()

        # Draw main environment
        self._draw_grid()
        self._draw_goals(env)
        self._draw_charging_stations(env)
        self._draw_shelfs(env)
        self._draw_agents(env)

        # Draw UI elements
        self._draw_legend(env)
        self._draw_order_status(env)

        if return_rgb_array:
            buffer = pyglet.image.get_buffer_manager().get_color_buffer()
            image_data = buffer.get_image_data()
            arr = np.frombuffer(image_data.get_data(), dtype=np.uint8)
            arr = arr.reshape(buffer.height, buffer.width, 4)
            arr = arr[::-1, :, 0:3]

        self.window.flip()
        return arr if return_rgb_array else self.isopen

    def _draw_grid(self):
        batch = pyglet.graphics.Batch()

        # Vertical lines
        for r in range(self.rows + 1):
            batch.add(
                2,
                gl.GL_LINES,
                None,
                (
                    "v2f",
                    (
                        0,
                        (self.grid_size + 1) * r + 1 + 50,
                        (self.grid_size + 1) * self.cols,
                        (self.grid_size + 1) * r + 1 + 50,
                    ),
                ),
                ("c3B", (*_GRID_COLOR, *_GRID_COLOR)),
            )

        # Horizontal lines
        for c in range(self.cols + 1):
            batch.add(
                2,
                gl.GL_LINES,
                None,
                (
                    "v2f",
                    (
                        (self.grid_size + 1) * c + 1,
                        50,
                        (self.grid_size + 1) * c + 1,
                        (self.grid_size + 1) * self.rows + 50,
                    ),
                ),
                ("c3B", (*_GRID_COLOR, *_GRID_COLOR)),
            )
        batch.draw()

    def _draw_charging_stations(self, env):
        """Draw charging stations with special indicators"""
        batch = pyglet.graphics.Batch()

        for station in env.charging_stations:
            x, y = station.x, station.y
            y = self.rows - y - 1  # pyglet rendering is reversed

            # Choose color based on occupancy
            station_color = _CHARGING_STATION_OCCUPIED if station.occupied else _CHARGING_STATION_COLOR

            # Draw charging station as a special square with lightning symbol
            batch.add(
                4,
                gl.GL_QUADS,
                None,
                (
                    "v2f",
                    (
                        (self.grid_size + 1) * x + 2,
                        (self.grid_size + 1) * y + 2 + 50,
                        (self.grid_size + 1) * (x + 1) - 1,
                        (self.grid_size + 1) * y + 2 + 50,
                        (self.grid_size + 1) * (x + 1) - 1,
                        (self.grid_size + 1) * (y + 1) - 1 + 50,
                        (self.grid_size + 1) * x + 2,
                        (self.grid_size + 1) * (y + 1) - 1 + 50,
                    ),
                ),
                ("c3B", 4 * station_color),
            )
        batch.draw()

        # Draw lightning symbols
        for station in env.charging_stations:
            x, y = station.x, station.y
            y = self.rows - y - 1

            # Draw a simple lightning bolt
            center_x = (self.grid_size + 1) * x + self.grid_size // 2 + 1
            center_y = (self.grid_size + 1) * y + self.grid_size // 2 + 1 + 50

            label = pyglet.text.Label(
                '⚡',
                font_name=self.font_name,
                font_size=12,
                x=center_x,
                y=center_y,
                anchor_x='center',
                anchor_y='center',
                color=(*_BLACK, 255)
            )
            label.draw()

    def _draw_shelfs(self, env):
        batch = pyglet.graphics.Batch()

        for shelf in env.shelfs:
            x, y = shelf.x, shelf.y
            y = self.rows - y - 1  # pyglet rendering is reversed

            # Determine shelf color based on status
            if shelf in env.request_queue:
                shelf_color = _SHELF_REQ_COLOR
            # elif shelf.in_order:
            #     # Use order color
            #
            #     order_idx = env.orders.index(shelf.in_order) if shelf.in_order in env.orders else 0
            #     # shelf_color = _ORDER_COLORS[order_idx % len(_ORDER_COLORS)]
            else:
                # Use capability color
                shelf_color = _GRAY #_CAPABILITY_COLORS[shelf.required_capability % len(_CAPABILITY_COLORS)]

            batch.add(
                4,
                gl.GL_QUADS,
                None,
                (
                    "v2f",
                    (
                        (self.grid_size + 1) * x + _SHELF_PADDING + 1,
                        (self.grid_size + 1) * y + _SHELF_PADDING + 1 + 50,
                        (self.grid_size + 1) * (x + 1) - _SHELF_PADDING,
                        (self.grid_size + 1) * y + _SHELF_PADDING + 1 + 50,
                        (self.grid_size + 1) * (x + 1) - _SHELF_PADDING,
                        (self.grid_size + 1) * (y + 1) - _SHELF_PADDING + 50,
                        (self.grid_size + 1) * x + _SHELF_PADDING + 1,
                        (self.grid_size + 1) * (y + 1) - _SHELF_PADDING + 50,
                    ),
                ),
                ("c3B", 4 * shelf_color),
            )
        batch.draw()

        # Draw capability numbers on shelves
        for shelf in env.shelfs:
            x, y = shelf.x, shelf.y
            y = self.rows - y - 1

            center_x = (self.grid_size + 1) * x + self.grid_size // 2 + 1
            center_y = (self.grid_size + 1) * y + self.grid_size // 2 + 1 + 50

            label = pyglet.text.Label(
                str(shelf.required_capability),
                font_name=self.font_name,
                font_size=self.small_font_size,
                x=center_x,
                y=center_y,
                anchor_x='center',
                anchor_y='center',
                color=(*_WHITE, 255)
            )
            label.draw()

    def _draw_goals(self, env):
        batch = pyglet.graphics.Batch()

        for i, goal in enumerate(env.goals):
            x, y = goal
            y = self.rows - y - 1  # pyglet rendering is reversed
            batch.add(
                4,
                gl.GL_QUADS,
                None,
                (
                    "v2f",
                    (
                        (self.grid_size + 1) * x + 1,
                        (self.grid_size + 1) * y + 1 + 50,
                        (self.grid_size + 1) * (x + 1),
                        (self.grid_size + 1) * y + 1 + 50,
                        (self.grid_size + 1) * (x + 1),
                        (self.grid_size + 1) * (y + 1) + 50,
                        (self.grid_size + 1) * x + 1,
                        (self.grid_size + 1) * (y + 1) + 50,
                    ),
                ),
                ("c3B", 4 * _GOAL_COLOR),
            )
        batch.draw()

        # Draw goal numbers
        for i, goal in enumerate(env.goals):
            x, y = goal
            y = self.rows - y - 1

            center_x = (self.grid_size + 1) * x + self.grid_size // 2 + 1
            center_y = (self.grid_size + 1) * y + self.grid_size // 2 + 1 + 50

            label = pyglet.text.Label(
                f'G{i}',
                font_name=self.font_name,
                font_size=self.small_font_size,
                x=center_x,
                y=center_y,
                anchor_x='center',
                anchor_y='center',
                color=(*_WHITE, 255)
            )
            label.draw()

    def _draw_agents(self, env):
        batch = pyglet.graphics.Batch()
        radius = self.grid_size / 3

        for agent in env.agents:
            col, row = agent.x, agent.y
            row = self.rows - row - 1  # pyglet rendering is reversed

            # Determine agent shape based on type
            if agent.type == AgentType.AGV:
                resolution = 6  # Hexagon
            elif agent.type == AgentType.PICKER:
                resolution = 4  # Square
            elif agent.type == AgentType.AGENT:
                resolution = 8  # Octagon
            else:
                raise ValueError("Agent type not recognized by environment.")

            # Make agent shape
            verts = []
            for i in range(resolution):
                angle = 2 * math.pi * i / resolution
                x = (
                    radius * math.cos(angle)
                    + (self.grid_size + 1) * col
                    + self.grid_size // 2
                    + 1
                )
                y = (
                    radius * math.sin(angle)
                    + (self.grid_size + 1) * row
                    + self.grid_size // 2
                    + 1
                    + 50
                )
                verts += [x, y]
            circle = pyglet.graphics.vertex_list(resolution, ("v2f", verts))

            # Determine color based on carrying status and battery
            if agent.battery < 15:
                draw_color = _CRITICAL_BATTERY_COLOR
            elif agent.battery < 30:
                draw_color = _LOW_BATTERY_COLOR
            elif agent.carrying_shelves:
                draw_color = _AGENT_LOADED_COLOR
            else:
                draw_color = _AGENT_COLOR

            gl.glColor3ub(*draw_color)
            circle.draw(gl.GL_POLYGON)

            # Draw agent ID
            center_x = (self.grid_size + 1) * col + self.grid_size // 2 + 1
            center_y = (self.grid_size + 1) * row + self.grid_size // 2 + 1 + 50

            label = pyglet.text.Label(
                str(agent.id),
                font_name=self.font_name,
                font_size=self.small_font_size,
                x=center_x,
                y=center_y,
                anchor_x='center',
                anchor_y='center',
                color=(*_WHITE, 255)
            )
            label.draw()

        # Draw direction indicators
        for agent in env.agents:
            col, row = agent.x, agent.y
            row = self.rows - row - 1

            batch.add(
                2,
                gl.GL_LINES,
                None,
                (
                    "v2f",
                    (
                        (self.grid_size + 1) * col + self.grid_size // 2 + 1,
                        (self.grid_size + 1) * row + self.grid_size // 2 + 1 + 50,
                        (self.grid_size + 1) * col + self.grid_size // 2 + 1
                        + (radius if agent.dir.value == Direction.RIGHT.value else 0)
                        + (-radius if agent.dir.value == Direction.LEFT.value else 0),
                        (self.grid_size + 1) * row + self.grid_size // 2 + 1 + 50
                        + (radius if agent.dir.value == Direction.UP.value else 0)
                        + (-radius if agent.dir.value == Direction.DOWN.value else 0),
                    ),
                ),
                ("c3B", (*_AGENT_DIR_COLOR, *_AGENT_DIR_COLOR)),
            )
        batch.draw()

        # Draw battery bars
        self._draw_battery_bars(env)

        # Draw capability badges for pickers
        self._draw_capability_badges(env)

        # Draw carrying indicators for AGVs
        self._draw_carrying_indicators(env)

        self._draw_sector_boundaries(env)

    def _draw_battery_bars(self, env):
        """Draw battery level bars above agents"""
        for agent in env.agents:
            col, row = agent.x, agent.y
            row = self.rows - row - 1

            bar_width = 20
            bar_height = 3
            bar_x = (self.grid_size + 1) * col + self.grid_size // 2 + 1 - bar_width // 2
            bar_y = (self.grid_size + 1) * row + 2 + 50

            # Background
            batch = pyglet.graphics.Batch()
            batch.add(
                4,
                gl.GL_QUADS,
                None,
                (
                    "v2f",
                    (
                        bar_x, bar_y,
                        bar_x + bar_width, bar_y,
                        bar_x + bar_width, bar_y + bar_height,
                        bar_x, bar_y + bar_height,
                    ),
                ),
                ("c3B", 4 * _BLACK),
            )
            batch.draw()

            # Battery level
            battery_width = int(bar_width * (agent.battery / 100))
            if battery_width > 0:
                battery_color = _FULL_BATTERY_COLOR if agent.battery > 30 else \
                    _LOW_BATTERY_COLOR if agent.battery > 15 else \
                        _CRITICAL_BATTERY_COLOR

                batch = pyglet.graphics.Batch()
                batch.add(
                    4,
                    gl.GL_QUADS,
                    None,
                    (
                        "v2f",
                        (
                            bar_x, bar_y,
                            bar_x + battery_width, bar_y,
                            bar_x + battery_width, bar_y + bar_height,
                            bar_x, bar_y + bar_height,
                        ),
                    ),
                    ("c3B", 4 * battery_color),
                )
                batch.draw()

    def _draw_capability_badges(self, env):
        """Draw capability badges for pickers"""
        for agent in env.agents:
            if agent.type == AgentType.PICKER and agent.capabilities:
                col, row = agent.x, agent.y
                row = self.rows - row - 1

                badge_x = (self.grid_size + 1) * col + self.grid_size - 3
                badge_y = (self.grid_size + 1) * row + self.grid_size - 3 + 50

                for i, cap in enumerate(sorted(agent.capabilities)):
                    offset_x = i * 8
                    color = _CAPABILITY_COLORS[cap % len(_CAPABILITY_COLORS)]

                    # Draw small colored square
                    batch = pyglet.graphics.Batch()
                    batch.add(
                        4,
                        gl.GL_QUADS,
                        None,
                        (
                            "v2f",
                            (
                                badge_x - offset_x, badge_y,
                                badge_x - offset_x + 6, badge_y,
                                badge_x - offset_x + 6, badge_y + 6,
                                badge_x - offset_x, badge_y + 6,
                            ),
                        ),
                        ("c3B", 4 * color),
                    )
                    batch.draw()

    def _draw_carrying_indicators(self, env):
        """Draw indicators for shelves being carried by AGVs"""
        for agent in env.agents:
            if agent.type == AgentType.AGV and agent.carrying_shelves:
                col, row = agent.x, agent.y
                row = self.rows - row - 1

                # Draw small shelf indicators
                indicator_x = (self.grid_size + 1) * col + 2
                indicator_y = (self.grid_size + 1) * (row + 1) - 8 + 50

                for i, shelf in enumerate(agent.carrying_shelves[:3]):  # Max 3 shown
                    offset_x = i * 8

                    # Color based on shelf capability
                    color = _CAPABILITY_COLORS[shelf.required_capability % len(_CAPABILITY_COLORS)]

                    batch = pyglet.graphics.Batch()
                    batch.add(
                        4,
                        gl.GL_QUADS,
                        None,
                        (
                            "v2f",
                            (
                                indicator_x + offset_x, indicator_y,
                                indicator_x + offset_x + 6, indicator_y,
                                indicator_x + offset_x + 6, indicator_y + 6,
                                indicator_x + offset_x, indicator_y + 6,
                            ),
                        ),
                        ("c3B", 4 * color),
                    )
                    batch.draw()

    def _draw_legend(self, env):
        """Draw legend explaining colors and symbols"""
        legend_y = 35
        legend_x = 10

        # Title
        title = pyglet.text.Label(
            'Legend:',
            font_name=self.font_name,
            font_size=self.legend_font_size,
            x=legend_x,
            y=legend_y,
            anchor_x='left',
            anchor_y='center',
            color=(*_BLACK, 255)
        )
        title.draw()

        # Charging station
        label = pyglet.text.Label(
            '⚡ Charging Station',
            font_name=self.font_name,
            font_size=self.small_font_size,
            x=legend_x + 60,
            y=legend_y,
            anchor_x='left',
            anchor_y='center',
            color=(*_BLACK, 255)
        )
        label.draw()

        # Agent types
        label = pyglet.text.Label(
            '⬡ AGV  ◼ Picker  ⬢ Agent',
            font_name=self.font_name,
            font_size=self.small_font_size,
            x=legend_x + 180,
            y=legend_y,
            anchor_x='left',
            anchor_y='center',
            color=(*_BLACK, 255)
        )
        label.draw()

        # Capabilities
        cap_text = 'Capabilities: '
        for i in range(min(env.num_capabilities, len(_CAPABILITY_COLORS))):
            cap_text += f'{i} '

        label = pyglet.text.Label(
            cap_text,
            font_name=self.font_name,
            font_size=self.small_font_size,
            x=legend_x + 320,
            y=legend_y,
            anchor_x='left',
            anchor_y='center',
            color=(*_BLACK, 255)
        )
        label.draw()

    def _draw_order_status(self, env):
        """Draw order status information"""
        status_y = 20
        status_x = 10

        # Title
        title = pyglet.text.Label(
            'Orders:',
            font_name=self.font_name,
            font_size=self.legend_font_size,
            x=status_x,
            y=status_y,
            anchor_x='left',
            anchor_y='center',
            color=(*_BLACK, 255)
        )
        title.draw()

        # Order details
        offset_x = 60
        for i, order in enumerate(env.orders[:5]):  # Show max 5 orders
            status_text = f'#{order.id}: {order.items_delivered}/{len(order.items)} items'

            # Color indicator
            order_color = _ORDER_COLORS[i % len(_ORDER_COLORS)]

            # Draw color box
            batch = pyglet.graphics.Batch()
            batch.add(
                4,
                gl.GL_QUADS,
                None,
                (
                    "v2f",
                    (
                        status_x + offset_x + i * 100, status_y - 3,
                        status_x + offset_x + i * 100 + 10, status_y - 3,
                        status_x + offset_x + i * 100 + 10, status_y + 7,
                        status_x + offset_x + i * 100, status_y + 7,
                    ),
                ),
                ("c3B", 4 * order_color),
            )
            batch.draw()

            label = pyglet.text.Label(
                status_text,
                font_name=self.font_name,
                font_size=self.small_font_size,
                x=status_x + offset_x + i * 100 + 15,
                y=status_y,
                anchor_x='left',
                anchor_y='center',
                color=(*_BLACK, 255)
            )
            label.draw()

        # Show completed orders count
        if env.completed_orders:
            completed_text = f'Completed: {len(env.completed_orders)}'
            label = pyglet.text.Label(
                completed_text,
                font_name=self.font_name,
                font_size=self.small_font_size,
                x=self.width - 100,
                y=status_y,
                anchor_x='left',
                anchor_y='center',
                color=(*_GREEN, 255)
            )
            label.draw()

    def _draw_sector_boundaries(self, env):
        """
        Draw colored sector boundaries and labels on the warehouse grid.

        The hull is computed from the rendered corners of every sector cell,
        ensuring edge rows and columns are fully covered.
        """
        import pyglet
        from pyglet import gl
        from scipy.spatial import ConvexHull
        import numpy as np

        _SECTOR_COLORS = [
            (255, 100, 100),
            (100, 255, 100),
            (100, 100, 255),
            (255, 255, 100),
            (255, 150, 255),
            (150, 255, 255),
            (200, 200, 200),
        ]
        _GOALSECTOR_COLOR = (255, 215, 0)
        _TEXT_COLOR = (0, 0, 0, 255)

        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

        rows = self.rows
        gs = self.grid_size
        y_offset = 50

        for sid in range(env.num_sectors):
            sector_indices = np.where(env.sectors == sid)[0]
            sector_points = env.points[sector_indices]

            if len(sector_points) == 0:
                continue

            # Build the hull from all four rendered corners of every cell.
            cell_corners = []

            for x, y in sector_points:
                render_y = rows - y - 1

                x0 = (gs + 1) * x + 1
                y0 = (gs + 1) * render_y + 1 + y_offset
                x1 = x0 + gs
                y1 = y0 + gs

                cell_corners.extend([
                    (x0, y0),
                    (x1, y0),
                    (x1, y1),
                    (x0, y1),
                ])

            cell_corners = np.asarray(cell_corners, dtype=np.float32)

            try:
                hull = ConvexHull(cell_corners)
                hull_vertices = cell_corners[hull.vertices]
            except Exception:
                continue

            polygon_coords = hull_vertices.flatten().tolist()

            color = (
                _GOALSECTOR_COLOR
                if sid in getattr(env, "goal_sectors", [])
                else _SECTOR_COLORS[sid % len(_SECTOR_COLORS)]
            )

            # Fill.
            gl.glColor4f(
                color[0] / 255.0,
                color[1] / 255.0,
                color[2] / 255.0,
                0.18,
            )
            pyglet.graphics.draw(
                len(hull_vertices),
                gl.GL_POLYGON,
                ("v2f", polygon_coords),
            )

            # Outline.
            gl.glColor4f(1.0, 1.0, 1.0, 1.0)
            pyglet.graphics.draw(
                len(hull_vertices),
                gl.GL_LINE_LOOP,
                ("v2f", polygon_coords),
            )

            # Label.
            cx, cy = env.sector_centers[sid]
            render_cy = rows - cy - 1

            label = pyglet.text.Label(
                f"S{sid}",
                font_name=self.font_name,
                font_size=self.small_font_size + 2,
                x=(gs + 1) * cx + gs / 2 + 1,
                y=(gs + 1) * render_cy + gs / 2 + 1 + y_offset,
                anchor_x="center",
                anchor_y="center",
                color=_TEXT_COLOR,
            )
            label.draw()

        gl.glDisable(gl.GL_BLEND)

