"""Official pickup state machine; existing shared-ct transport/placement."""
from coordinator import Coordinator as CarryCoordinator
from official_pickup import OfficialPickup
from official_placement import OfficialPlacement


class Coordinator(CarryCoordinator):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.pickup=OfficialPickup(self)
        self.placement=OfficialPlacement(self)
        self.official_placement_active=False

    def __call__(self,ct):
        if self.stage in ('lower','release','complete'):
            self.official_placement_active=True
            return self.placement.step(ct)
        if self.stage in ('settle','approach','acquire','lift','failed'):
            result=self.pickup.step(ct)
            if result is not None:return result
        result=super().__call__(ct)
        if self.stage=='lower':
            self.official_placement_active=True
            return self.placement.step(ct)
        return result

    def cooperative_feedback(self,env,index,torque):
        if self.stage in ('settle','approach','acquire','lift','lower','release','complete'):
            return torque
        return super().cooperative_feedback(env,index,torque)
