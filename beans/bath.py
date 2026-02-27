"""Abstract base class for thermal bath."""


class Bath:
    def __init__(self, *args, **kwargs):
        pass

    def get_collision_operator(self, x, *args, **kwargs):
        raise NotImplementedError
