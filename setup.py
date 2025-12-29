from setuptools import setup, find_packages

HYPEN_E_DOT = '-e .'
def get_requirements(file_path):
    "this function will return the list of requirements"
    requirements = []
    with open(file_path, 'r') as file_obj:
        requirements = file_obj.readlines()
    requirements = [req.strip() for req in requirements if req.strip() and not req.startswith('#')]
    if HYPEN_E_DOT in requirements:
        requirements.remove(HYPEN_E_DOT)
        
    return requirements

setup(
    name="mlproject2",
    version="0.1.0",
    author="Burak",
    author_email="crossdarkspine@gmail.com",
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt')
    
)