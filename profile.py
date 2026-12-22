"""Parameterized 3-node cluster (1 coordinator + 2 workers) for
Adaptive and Communication-Aware Video Frame Selection in Heterogeneous Systems.

Instructions:
Wait until all nodes show 'Ready'. SSH into 'coordinator' and verify
connectivity to 10.10.1.2 (worker-1) and 10.10.1.3 (worker-2).
Extra local storage is mounted at /mydata, and this repo is at /local/repository.
"""

import geni.portal as portal
import geni.rspec.pg as pg
import geni.rspec.emulab as emulab

# 1. Create the CloudLab portal context for parameters
pc = portal.Context()

# 2. Define launch-time form parameters
pc.defineParameter(
    "os_image",
    "Operating System Image",
    portal.ParameterType.IMAGE,
    "urn:publicid:IDN+emulab.net+image+emulab-ops//UBUNTU22-64-STD",
    [
        ("urn:publicid:IDN+emulab.net+image+emulab-ops//UBUNTU22-64-STD", "Ubuntu 22.04 LTS"),
        ("urn:publicid:IDN+emulab.net+image+emulab-ops//UBUNTU24-64-STD", "Ubuntu 24.04 LTS"),
    ],
    longDescription="Ubuntu 22.04 is the safest default for AI/video packages and future CUDA drivers."
)

pc.defineParameter(
    "coord_hw",
    "Coordinator Hardware Type (optional)",
    portal.ParameterType.STRING,
    "",
    longDescription="Leave blank for any available CPU server, or specify a type like c6525-25g or m510."
)

pc.defineParameter(
    "worker1_hw",
    "Worker-1 Hardware Type (optional)",
    portal.ParameterType.STRING,
    "",
    longDescription="Leave blank for CPU prototyping. Later, enter a GPU node type (e.g., r7525 or d8545)."
)

pc.defineParameter(
    "worker2_hw",
    "Worker-2 Hardware Type (optional)",
    portal.ParameterType.STRING,
    "",
    longDescription="Leave blank for CPU prototyping, or choose a different server type to test hardware heterogeneity."
)

pc.defineParameter(
    "storage_gb",
    "Extra Local Storage per Node (GB)",
    portal.ParameterType.INTEGER,
    50,
    longDescription="Temporary local disk mounted at /mydata for videos, frames, and Python environments. Set to 0 to disable."
)

# Bind the user's selected values
params = pc.bindParameters()

# 3. Start building the hardware blueprint (RSpec)
request = pc.makeRequestRSpec()

# Create a private LAN connecting all 3 nodes
lan = request.LAN("cluster-lan")
lan.best_effort = True  # Avoids strict mapper failures when mixing different server types

# Define our 3 nodes: (node_name, role, private_ip, hardware_type)
nodes_config = [
    ("coordinator", "coordinator", "10.10.1.1", params.coord_hw),
    ("worker-1",    "worker",      "10.10.1.2", params.worker1_hw),
    ("worker-2",    "worker",      "10.10.1.3", params.worker2_hw),
]

for name, role, ip_addr, hw_type in nodes_config:
    # Request a real physical server (bare-metal)
    node = request.RawPC(name)
    node.disk_image = params.os_image

    # Apply a specific server model if the user typed one in
    if hw_type.strip():
        node.hardware_type = hw_type.strip()

    # Connect node to the private LAN with a fixed IP address
    iface = node.addInterface("eth1")
    iface.addAddress(pg.IPv4Address(ip_addr, "255.255.255.0"))
    lan.addInterface(iface)

    # Attach extra temporary local storage at /mydata
    if params.storage_gb > 0:
        bs = node.Blockstore(name + "-bs", "/mydata")
        bs.size = str(params.storage_gb) + "GB"

    # Run our automatic setup script on boot
    node.addService(
        pg.Execute(
            shell="bash",
            command="sudo /bin/bash /local/repository/setup.sh " + role
        )
    )

# 4. Output the final blueprint to CloudLab
pc.printRequestRSpec(request)