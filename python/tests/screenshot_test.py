# @license
# Copyright 2020 Google Inc.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests basic screenshot functionality."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import urlencode

import neuroglancer
import numpy as np
import tornado.httputil
import tornado.web
from neuroglancer.server import EventStreamHandler
from neuroglancer.trackable_state import TrackableState
from neuroglancer.viewer_config_state import ConfigState
from neuroglancer.viewer_state import ViewerState


def test_screenshot_request_follows_pending_shared_state():
    config_state = TrackableState(ConfigState)

    class SharedState(TrackableState[ViewerState]):
        @property
        def raw_state_and_generation(self):
            snapshot = super().raw_state_and_generation
            if snapshot[1] == initial_shared_generation:
                # Publish both updates after the server has read the old shared
                # state, but before it can read config state again.
                self.set_state({"title": "updated"})
                config_state.set_state({"screenshot": "0"})
            return snapshot

    shared_state = SharedState(ViewerState)
    initial_shared_generation = shared_state.state_generation
    arguments = {
        "c": "test-client",
        "gs": initial_shared_generation,
        "gc": config_state.state_generation,
    }
    messages = []

    async def receive_updates():
        viewer = SimpleNamespace(shared_state=shared_state, config_state=config_state)
        handler = EventStreamHandler(
            tornado.web.Application(),
            tornado.httputil.HTTPServerRequest(
                start_line=tornado.httputil.RequestStartLine(
                    "GET", f"/events/viewer?{urlencode(arguments)}", "HTTP/1.0"
                ),
                connection=Mock(),
            ),
            server=SimpleNamespace(
                viewers={"viewer": viewer},
                loop=asyncio.get_running_loop(),
            ),
        )

        def write(message):
            messages.append(json.loads(message.removeprefix("data: ")))
            if len(messages) == 2:
                handler._closed = True
                handler._wake_up()

        with patch.object(handler, "write", write), patch.object(handler, "flush"):
            await asyncio.wait_for(handler.get("viewer"), timeout=5)

    asyncio.run(receive_updates())
    assert [(message["k"], message["s"]) for message in messages] == [
        ("s", {"title": "updated"}),
        ("c", {"screenshot": "0"}),
    ]


def test_screenshot_basic(webdriver):
    a = np.array([[[255]]], dtype=np.uint8)
    with webdriver.viewer.txn() as s:
        s.dimensions = neuroglancer.CoordinateSpace(
            names=["x", "y", "z"], units="nm", scales=[1, 1, 1]
        )
        s.layers.append(
            name="a",
            layer=neuroglancer.ImageLayer(
                source=neuroglancer.LocalVolume(data=a, dimensions=s.dimensions),
                shader="void main () { emitRGB(vec3(1.0, 0.0, 0.0)); }",
            ),
        )
        s.layout = "xy"
        s.cross_section_scale = 1e-6
        s.show_axis_lines = False
        s.position = [0.5, 0.5, 0.5]
    screenshot = webdriver.viewer.screenshot(size=[10, 10]).screenshot
    np.testing.assert_array_equal(
        screenshot.image_pixels,
        np.tile(np.array([255, 0, 0, 255], dtype=np.uint8), (10, 10, 1)),
    )
