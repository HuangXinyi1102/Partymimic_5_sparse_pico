import math
class Buttons:
    def __init__(self):
        self.active=False
        self.armed=False
        self.first=None

    def update(self,now,l,r,ready):
        if not ready or not all(math.isfinite(x) and 0<=x<=1 for x in (l,r)):
            self.__init__()
        elif max(l,r)<.2:
            self.armed=True
            self.first=None
        elif self.armed:
            if self.first is None and max(l,r)>=.8:
                self.first=now
            if self.first is not None:
                if now-self.first>.2:
                    self.armed=False
                elif min(l,r)>=.8:
                    self.active=not self.active
                    self.armed=False
        return self.active

