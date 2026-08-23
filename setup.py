from setuptools import setup, find_packages

setup(
    name="xai-auditor",
    version="0.2.1",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
)
