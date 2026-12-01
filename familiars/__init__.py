"""Familiars. Neural AI models for playing some computer games
-----

*A familiar is a magical spirit or creature that,
according to European folklore and witchcraft traditions,
serves a witch, sorcerer, or mage, assisting them in sorcery,
protecting them from enemies, and often acting as a loyal companion.*

Links:
-----

+ **GitHub:** https://github.com/IgorNk500/familiars
+ **Readme:** https://github.com/IgorNk500/familiars/blob/main/README.md
+ **Documentation:** https://github.com/IgorNk500/familiars/wiki
+ **Issues:** https://github.com/IgorNk500/familiars/issues
+ **Changelog:** https://github.com/IgorNk500/familiars/blob/main/CHANGELOG.md


MIT License

Copyright (c) 2026 IgorNk500

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
__version__ = "0.1"
__author__ = "IgorNk500"
__all__ = [
    "pipeline", "FamiliarIO", "EvolManager", "EvolTrainer", "GameActions", "GameAction", "GameTrigger",
    "FamiliarModel", "FamiliarConfig",
    "NormalDataFamiliarModel", "NormalDataFamiliarConfig",
    "NormalScreenFamiliarModel", "NormalScreenFamiliarConfig",
    "EvolDataFamiliarModel", "EvolDataFamiliarConfig",
    "EvolScreenFamiliarModel", "EvolScreenFamiliarConfig"
]

from .actions import GameActions, GameAction, GameTrigger
from .evol import EvolManager, EvolTrainer
from .io import FamiliarIO
from .models import EvolDataFamiliarModel, EvolDataFamiliarConfig
from .models import EvolScreenFamiliarModel, EvolScreenFamiliarConfig
from .models import FamiliarModel, FamiliarConfig
from .models import NormalDataFamiliarModel, NormalDataFamiliarConfig
from .models import NormalScreenFamiliarModel, NormalScreenFamiliarConfig
from .pipeline import pipeline
