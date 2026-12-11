"""Summarise supplied path geometry for Director reasoning; no execution gates."""
import math


def path_opportunities(context):
    opportunities=[]
    for actor in context['nearby_vehicles']+context.get('optional_added_participants',[]):
        points=actor.get('path_relative_waypoints_m',[])
        if not actor.get('selectable') or not actor['category'].startswith('vehicle.') or len(points)<2:continue
        distance=0.;entry=None
        half=1.+actor['dimensions_m'][1]/2
        for segment,(a,b) in enumerate(zip(points,points[1:])):
            length=math.dist(a,b)
            dy=b[1]-a[1]
            if abs(a[1])<=half:
                fraction=0.
            elif dy and min(a[1],b[1])<=half and max(a[1],b[1])>=-half:
                fraction=((-half if a[1]<0 else half)-a[1])/dy
            else:
                distance+=length;continue
            x=a[0]+fraction*(b[0]-a[0])
            if x>0:
                entry=(x,distance+fraction*length,segment,fraction);break
            distance+=length
        if entry is None:continue
        x,distance,segment,fraction=entry
        # A supplied route can turn again far beyond this conflict. Use local
        # travel after entry, not its final heading 100m down the road.
        remaining=10.;dx=dy=0.
        for j in range(segment,len(points)-1):
            a,b=points[j:j+2];length=math.dist(a,b)
            usable=length*(1.-fraction) if j==segment else length
            dx,dy=b[0]-a[0],b[1]-a[1]
            remaining-=usable
            if remaining<=0:break
        norm=math.hypot(dx,dy)
        local_alignment=dx/norm if norm else 0.
        v=actor['speed_mps'];limit=actor.get('speed_ceiling_mps',14.)
        vmax=max(v,limit);accel=3.;t_acc=max(0.,(vmax-v)/accel)
        accel_distance=v*t_acc+.5*accel*t_acc*t_acc
        earliest=((-v+math.sqrt(v*v+2*accel*distance))/accel if distance<=accel_distance
                  else t_acc+(distance-accel_distance)/max(.1,vmax))
        opportunities.append(dict(actor_id=actor['actor_id'],ws_label=actor['ws_label'],
            corridor_entry_forward_m=round(x,2),path_distance_to_entry_m=round(distance,2),
            post_entry_forward_alignment=round(local_alignment,3),
            geometry_hint='joins_forward_direction' if local_alignment>.7 else 'transverse_or_opposing_path',
            earliest_entry_s_kinematic_lower_bound=round(earliest,2),
            ego_constant_speed_arrival_s=round(max(0.,x-2.3)/context['ego_speed_mps'],2)
                if context['ego_speed_mps']>.2 else None))
    return sorted(opportunities,key=lambda x:x['path_distance_to_entry_m'])
