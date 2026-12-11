"""Approximate v3 semantic conditioning from the runtime's metric lane/box truth."""
from __future__ import annotations
import cv2
import numpy as np

# RGB colors from interactive_drive.colors, converted only at the OpenCV edge.
LANE_RGB=(98,183,249)
BOUNDARY_RGB=(253,1,232)
CAR_RGB=(0,46,136)
CAR_EDGE_RGB=(126,206,255)


def camera_points(xyz,state):
    ego=state['ego'];camera=state['camera'];forward=np.asarray(ego['heading_xy'],float)
    left=np.array([-forward[1],forward[0]])
    relative=np.asarray(xyz,float)-np.array([*ego['position_xy_m'],camera['height_m']])
    return np.column_stack((-relative[:,:2]@left,-relative[:,2],relative[:,:2]@forward))


def project(points,camera):
    k=camera['intrinsics'];depth=points[:,2]
    return np.column_stack((k['fx_px']*points[:,0]/depth+k['cx_px'],
                            k['fy_px']*points[:,1]/depth+k['cy_px']))


def clip_near(points,near=.3):
    # Sutherland-Hodgman in camera space, before perspective division.
    result=[]
    for a,b in zip(points,np.roll(points,-1,axis=0)):
        inside_a=a[2]>=near;inside_b=b[2]>=near
        if inside_a:result.append(a)
        if inside_a!=inside_b:result.append(a+(b-a)*(near-a[2])/(b[2]-a[2]))
    return np.asarray(result)


def render_hdmap(scene,state):
    camera=state['camera'];width,height=camera['width_px'],camera['height_px']
    image=np.zeros((height,width,3),np.uint8)
    for rail in scene['lane_geometry']:
        points=np.asarray(rail['xy_m'],float)
        points=camera_points(np.column_stack((points,np.zeros(len(points)))),state)
        color=LANE_RGB if rail['role'] in ('dash','center') else BOUNDARY_RGB
        for i,(a,b) in enumerate(zip(points[:-1],points[1:])):
            if rail['role']=='dash' and i//3%2:continue
            if max(a[2],b[2])<.3 or min(a[2],b[2])>150:continue
            if a[2]<.3:a=a+(b-a)*(.3-a[2])/(b[2]-a[2])
            if b[2]<.3:b=b+(a-b)*(.3-b[2])/(a[2]-b[2])
            uv=np.clip(project(np.array([a,b]),camera),-20000,20000).astype(np.int32)
            cv2.line(image,tuple(uv[0]),tuple(uv[1]),color[::-1],3,cv2.LINE_AA)
    faces=[]
    for actor in state['actors']:
        pos=np.asarray(actor['position_xy_m'],float);forward=np.asarray(actor['heading_xy'],float)
        left=np.array([-forward[1],forward[0]])
        length,width_m=actor['dimensions_m'][:2]
        height_m=actor['appearance'].get('height_m',1.72)
        corners=np.array([pos+sx*length*.5*forward+sy*width_m*.5*left
                          for sx,sy in [(-1,-1),(-1,1),(1,1),(1,-1)]])
        xyz=np.vstack((np.column_stack((corners,np.zeros(4))),
                       np.column_stack((corners,np.full(4,height_m)))))
        points=camera_points(xyz,state)
        for indices in [(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:
            face=clip_near(points[list(indices)])
            if len(face)>=3 and face[:,2].mean()<150:faces.append((face[:,2].mean(),face))
    for _,face in sorted(faces,key=lambda item:-item[0]):
        uv=np.clip(project(face,camera),-20000,20000).astype(np.int32)
        cv2.fillConvexPoly(image,uv,CAR_RGB[::-1],cv2.LINE_AA)
        cv2.polylines(image,[uv],True,CAR_EDGE_RGB[::-1],2,cv2.LINE_AA)
    return cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
