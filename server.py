# server.py

import torch
from collections import OrderedDict


class Server:
    def __init__(self):
        pass

    def federated_average(self, client_weights):
        """
        client_weights = [
            state_dict_1,
            state_dict_2,
            ...
        ]
        """

        avg_weights = OrderedDict()

        # Get keys from first client
        for key in client_weights[0].keys():

            avg_weights[key] = torch.zeros_like(client_weights[0][key])

            # Sum all client weights
            for client in client_weights:
                avg_weights[key] += client[key]

            # Average
            avg_weights[key] = avg_weights[key] / len(client_weights)

        return avg_weights