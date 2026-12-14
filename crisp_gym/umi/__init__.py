"""UMI-style relative-pose training and deployment on top of LeRobot.

The modules in this package must not import ROS, ``crisp_py`` or anything else that is only
available on the robot PC: ``pose_repr``, ``relative_features``, ``dataset``, ``gripper``,
``deploy`` and ``train`` also run inside the training container, which only has LeRobot installed.
See docs/umi-lerobot.md for the design and the decisions behind it.
"""
