# See the Documenteer docs for how to customize conf.py:
# https://documenteer.lsst.io/technotes/

from documenteer.conf.technote import *  # noqa F401 F403

exclude_patterns.append("notebooks")

# myst instead  of nbsphinx
jupyter_execute_notebooks = "off"