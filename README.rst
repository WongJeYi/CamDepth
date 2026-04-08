=============================================
CamDepth: Native Android NPU Depth Estimation
=============================================

.. image:: https://img.shields.io/badge/MinSDK-29-green.svg
   :target: https://android-arsenal.com/api?level=29
   :alt: Android MinSDK

.. image:: https://img.shields.io/badge/C++-17-blue.svg
   :target: https://isocpp.org/
   :alt: C++17

.. image:: https://img.shields.io/badge/Qualcomm-QAIRT_2.26-red.svg
   :target: https://developer.qualcomm.com/software/qualcomm-ai-engine-direct
   :alt: Qualcomm QNN

CamDepth is a high-performance, native C++ Android application designed to leverage a Snapdragon-powered smartphone for real-time computer vision. 

It utilizes the **Qualcomm Hexagon Tensor Processor (HTP)** via the QNN SDK to run "Depth Anything" models entirely on-device. By decoupling the CameraX feed from the NPU inference thread, the app achieves real-time RGB tracking while concurrently generating robust depth maps and native hardware odometry.

🚀 Key Features
===============

* **Zero-Copy Camera Pipeline**: Uses ``AHardwareBuffer`` and C++ NDK to bypass JVM overhead, ensuring the RGB stream stays at a locked 60 FPS.
* **Hardware NPU Acceleration**: Direct integration with the Qualcomm AI Engine (QNN API) to run heavy 518x518 depth estimation models on the Snapdragon HTP.
* **Decoupled Triple-Buffer Architecture**: The CPU and NPU never block each other. Preprocessing, inference, and data dispatching run on completely isolated threads.
* **Native Odometry**: Fuses ARCore translation data and the Android ``TYPE_ROTATION_VECTOR`` MEMS sensor for drift-less 6DoF tracking.

📋 Prerequisites
================

* **Android Studio** (Koala or newer) with the NDK installed.
* **Physical Android Device** with a Snapdragon SoC (Emulators do not have Hexagon NPUs).
* **Qualcomm AI Engine Direct SDK (QAIRT)** ``v2.26.2.240911``.

🛠️ Setup & Installation
========================

Because this project relies on proprietary Qualcomm AI backend libraries, you must manually place the SDK binaries into the project folder before building.

1. Configure the JNI Libraries
------------------------------
1. Open standard Windows File Explorer (or your OS equivalent).
2. Navigate to your cloned Android Studio project folder:
   ``...\CamDepth\app\src\main\``
3. Inside ``main``, create a new folder called **``jniLibs``** *(Note: this is case-sensitive!)*.
4. Inside ``jniLibs``, create a sub-folder called **``arm64-v8a``**.
5. Locate your downloaded Qualcomm SDK folder:
   ``...\qairt\2.26.2.240911\lib\aarch64-android\``
6. Copy **everything** inside that Qualcomm folder (all ``.so`` files, including ``libSNPE.so``, ``libGenie.so``, and all ``libQnn*.so`` backends).
7. Paste them into your newly created ``CamDepth\app\src\main\jniLibs\arm64-v8a\`` directory.

2. Device Specific Optimizations (Honor / Huawei)
-------------------------------------------------
Some Android manufacturers use aggressive background task killers (like Honor's iAware) that will crash high-compute NPU threads. 

If you are using an Honor device, connect your phone to your PC and run the following ADB command to disable the interference:

.. code-block:: bash

   adb shell pm uninstall -k --user 0 com.hihonor.iaware

3. Build the Project
--------------------
1. Open the project in Android Studio.
2. Let Gradle sync. The ``CMakeLists.txt`` will automatically link against the Qualcomm ``.so`` files you just provided.
3. Build and run on your physical Snapdragon device.

Architecture Overview
========================

CamDepth is structured for maximum compute efficiency on mobile hardware:

1. **Input:** CameraX -> C++ JNI -> Triple-Buffer Queue.
2. **Inference:** NPU wakes up -> Generates ``dav3`` depth map -> Hands off to the post-processing thread.
3. **Odometry:** Grabs ARCore Pose and hardware IMU state synchronized with the depth frame.

Future Plans (Robotics & ROS 2)
==================================

The ultimate goal of CamDepth is to act as a standalone, native robotics brain for drones and rovers. Upcoming roadmap features include:

* **Native ROS 2 Cross-Compilation:** Compiling ``rclcpp`` and ROS 2 core libraries via the Android NDK to turn the phone into a native ROS node.
* **Nav2 Integration:** Publishing ``/odom``, ``/tf``, ``/camera_info``, and ``/depth`` topics natively to interface with the Nav2 Costmap and planner.
* **3D Point Cloud Unprojection:** C++ layer optimization to instantly convert the 2D depth map into a downsampled 3D Point Cloud for obstacle avoidance.
* **Flight Controller Bridge:** Direct UDP/Serial communication to an ESP32 for passing ``/cmd_vel`` velocity instructions.

License
==========

Source code is available at: https://github.com/WongJeYi/CamDepth
