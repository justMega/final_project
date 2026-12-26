# Create (once) and build the live platform + app for the data_live design.
#   C:\AMDDesignTools\2026.1\Vitis\bin\vitis.bat -s make_live_app.py      (from vitis_part)
# platform live_platform <- ../vivado_live/data_live_wrapper.xsa
# app      imu_live_app  <- imu_live_src/main.c (copied into the app's src folder)
import os
import shutil
import vitis

here = os.path.dirname(os.path.abspath(__file__))
xsa = os.path.normpath(os.path.join(here, "..", "vivado_live", "data_live_wrapper.xsa"))

client = vitis.create_client()
client.set_workspace(path=here)

if not os.path.isdir(os.path.join(here, "live_platform")):
    client.create_platform_component(name="live_platform", hw_design=xsa, os="standalone",
                                     cpu="ps7_cortexa9_0", domain_name="standalone_ps7_cortexa9_0",
                                     compiler="gcc")
platform = client.get_component(name="live_platform")
print("PLATFORM BUILD:", platform.build())

if not os.path.isdir(os.path.join(here, "imu_live_app")):
    client.create_app_component(name="imu_live_app",
                                platform=os.path.join(here, "live_platform", "export", "live_platform", "live_platform.xpfm"),
                                domain="standalone_ps7_cortexa9_0")
shutil.copy(os.path.join(here, "imu_live_src", "main.c"), os.path.join(here, "imu_live_app", "src", "main.c"))
app = client.get_component(name="imu_live_app")
print("APP BUILD:", app.build())
vitis.dispose()
