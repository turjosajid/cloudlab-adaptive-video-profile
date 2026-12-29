import geni.portal as portal
import geni.rspec.pg as pg

pc = portal.Context()
request = pc.makeRequestRSpec()

DISK_IMAGE = "urn:publicid:IDN+emulab.net+image+emulab-ops//UBUNTU22-64-STD"
REPO_URL = "https://github.com/turjosajid/cloudlab-adaptive-video-profile.git"

node_specs = [
    ("coordinator", "c220g5", "10.10.1.1"),  # CPU Coordinator (40T Xeon, 192 GB RAM)
    ("worker-1",    "d7525",  "10.10.1.2"),  # Fast GPU Worker (1x NVIDIA A30, 24 GB)
    ("worker-2",    "c240g5", "10.10.1.3"),  # Slow GPU Worker (1x NVIDIA P100, 16 GB)
]

lan = request.LAN("lan")
lan.best_effort = True
lan.link_multiplexing = True

for name, hw_type, ip in node_specs:
    node = request.RawPC(name)
    node.hardware_type = hw_type
    node.disk_image = DISK_IMAGE

    iface = node.addInterface("if-{}".format(name))
    iface.addAddress(pg.IPv4Address(ip, "255.255.255.0"))
    lan.addInterface(iface)

    bs = node.Blockstore("bs-{}".format(name), "/mydata")
    bs.size = "100GB"

    node.addService(
        pg.Execute(
            shell="bash",
            command="REPO_URL='{}' bash /local/repository/setup.sh > /tmp/setup.log 2>&1".format(REPO_URL),
        )
    )

pc.printRequestRSpec(request)