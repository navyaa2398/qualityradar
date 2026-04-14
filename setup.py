from setuptools import setup, find_packages

setup(
    name="qualityradar",
    version="0.1.0",
    description="Statistical Auditing and Annotation Quality Monitoring System",
    author="A Vaibhav",
    packages=find_packages(exclude=["tests*", "examples*", "pipeline*"]),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24.0",
    ],
    extras_require={
        "dashboard": [
            "dash>=2.14.0",
            "dash-bootstrap-components>=1.5.0",
            "plotly>=5.18.0",
        ],
        "pipeline": [
            "pyspark>=3.4.0",
        ],
        "dev": ["pytest>=8.0", "pytest-cov"],
    },
)
