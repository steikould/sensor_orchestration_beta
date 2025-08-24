"""
This is the setup script for the fuel-pump-anomaly-detection project.
"""

from setuptools import setup, find_packages

# Read the contents of the requirements.txt file
with open('requirements.txt') as f:
    requirements = f.read().splitlines()

setup(
    name='fuel-pump-anomaly-detection',
    version='0.1.0',
    author='Jules',
    description='An industrial-grade ML pipeline for fuel pump anomaly detection.',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',

    # Specify that packages are in the 'src' directory
    package_dir={'': 'src'},

    # Automatically find all packages in the 'src' directory
    packages=find_packages(where='src'),

    # List of dependencies
    install_requires=requirements,

    # Specify the required Python version
    python_requires='>=3.8',

    classifiers=[
        'Development Status :: 3 - Alpha',
        'Intended Audience :: Developers',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License', # Example license
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
    keywords='anomaly-detection machine-learning mlops gcp time-series'
)
