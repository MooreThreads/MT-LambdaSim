# Copyright 2026 Moore Threads
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-Python RGB, RGBA and HSV color values."""

from __future__ import annotations

from math import isfinite


ColorRGB = tuple[float, float, float]
ColorRGBA = tuple[float, float, float, float]
ColorHSV = tuple[float, float, float]


def _require_components(
    value: object,
    label: str,
    count: int,
) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be an iterable of {count} numbers")
    try:
        components = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(
            f"{label} must be an iterable of {count} numbers",
        ) from exc
    if len(components) != count:
        raise ValueError(f"{label} must contain exactly {count} numbers")
    result: list[float] = []
    for index, component in enumerate(components):
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise TypeError(f"{label}[{index}] must be an int or float")
        normalized = float(component)
        if not isfinite(normalized):
            raise ValueError(f"{label}[{index}] must be finite")
        result.append(normalized)
    return tuple(result)


def validate_rgb(rgb: object) -> ColorRGB:
    """Validate one RGB value without changing its finite components."""

    return _require_components(rgb, "rgb", 3)  # type: ignore[return-value]


def validate_rgba(
    rgba: object,
) -> ColorRGBA:
    """Validate four finite components without clamping or premultiplying."""

    return _require_components(rgba, "rgba", 4)  # type: ignore[return-value]


def validate_hsv(hsv: object) -> ColorHSV:
    """Validate HSV and normalize only hue to the canonical degree range."""

    hue, saturation, value = _require_components(hsv, "hsv", 3)
    if hue == 360.0:
        hue = 0.0
    if hue < 0.0 or hue >= 360.0:
        raise ValueError("hue must be in the range [0, 360]")
    return hue, saturation, value


def rgb_to_hsv(rgb: ColorRGB) -> ColorHSV:
    """Convert finite RGB to HSV without clamping RGB or S/V."""

    red, green, blue = validate_rgb(rgb)
    maximum = max(red, green, blue)
    minimum = min(red, green, blue)
    chroma = maximum - minimum
    if chroma == 0.0:
        return 0.0, 0.0, maximum

    if maximum == red:
        hue = 60.0 * (((green - blue) / chroma) % 6.0)
    elif maximum == green:
        hue = 60.0 * (((blue - red) / chroma) + 2.0)
    else:
        hue = 60.0 * (((red - green) / chroma) + 4.0)
    saturation = 0.0 if maximum == 0.0 else chroma / maximum
    return hue % 360.0, saturation, maximum


def hsv_to_rgb(hsv: ColorHSV) -> ColorRGB:
    """Convert finite HSV to RGB without clamping the result."""

    hue, saturation, value = validate_hsv(hsv)
    if saturation == 0.0:
        return value, value, value

    sector = hue / 60.0
    index = int(sector) % 6
    chroma = value * saturation
    second = chroma * (1.0 - abs((sector % 2.0) - 1.0))
    minimum = value - chroma
    candidates = (
        (chroma, second, 0.0),
        (second, chroma, 0.0),
        (0.0, chroma, second),
        (0.0, second, chroma),
        (second, 0.0, chroma),
        (chroma, 0.0, second),
    )
    red, green, blue = candidates[index]
    return red + minimum, green + minimum, blue + minimum


__all__ = [
    "ColorHSV",
    "ColorRGB",
    "ColorRGBA",
    "hsv_to_rgb",
    "rgb_to_hsv",
    "validate_hsv",
    "validate_rgb",
    "validate_rgba",
]
