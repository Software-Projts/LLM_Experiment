from flask import Blueprint
# import nurel-network.py
import nurel_network

routes = Blueprint("routes", __name__)


@routes.get("/")
def home():
    
    # nurel_network.test_multilayer_network()
    return nurel_network.test_multilayer_network()
    
    
