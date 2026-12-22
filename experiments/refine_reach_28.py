"""Bound reachable mouth centers using joint-limited forward kinematics and a covering grid."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from reach_28 import OUT, ROOT, capsule_distance


def forward(chain, angles):
    points=np.broadcast_to(chain["center"],(len(angles),3)).copy()
    for link in chain["chain"][:3]:
        for joint in reversed(link["joints"]):
            angle=angles[joint["name"]].to_numpy()-joint["ref"]
            axis=np.array(joint["axis"])
            assert np.isclose(np.linalg.norm(axis),1)
            c=np.cos(angle)[:,None]
            points=points*c+np.cross(axis,points)*np.sin(angle)[:,None]+(points@axis)[:,None]*axis*(1-c)
        q=link["quat"]
        points=Rotation.from_quat([*q[1:],q[0]]).apply(points)+link["offset"]
    return points


def cover(chain):
    import pandas as pd
    joints=[j for link in chain["chain"][:3] for j in link["joints"]]
    names=[j["name"] for j in joints]
    # Subdivision counts from distal to proximal. Each representative is a cell midpoint.
    axes=[]
    margin=0.
    lever=np.linalg.norm(chain["center"])
    for link in chain["chain"][:3]:
        for j in link["joints"]:
            lo,hi=j["limits"]
            n=int(np.ceil((hi-lo)/.07))
            w=(hi-lo)/n
            axes.append(lo+(np.arange(n)+.5)*w)
            margin+=2*lever*np.sin(w/4)
        lever+=np.linalg.norm(link["offset"])
    grid=pd.DataFrame(dict(zip(names,(x.ravel() for x in np.meshgrid(*axes,indexing="ij")))))
    cloud=forward(chain,grid)
    hull=cloud[ConvexHull(cloud).vertices]
    # Allow arbitrary head articulation. The head joint cannot change the radial length from head to tip.
    head_to_surface=np.linalg.norm(cloud,axis=1).max()+margin+max(chain["radii"])
    head_pivot=sum(np.linalg.norm(l["offset"]) for l in chain["chain"][3:-1])
    upper=head_to_surface+head_pivot
    # Express the root in the moving head frame. The rotating vector has fixed length.
    head=chain["chain"][3]
    assert all(np.linalg.norm(l["offset"])==0 for l in chain["chain"][4:-1])
    steps=[]
    centers=[]
    for joint in head["joints"]:
        lo,hi=joint["limits"]
        count=int(np.ceil((hi-lo)/.04))
        width=(hi-lo)/count
        steps.append(width)
        centers.append(lo+(np.arange(count)+.5)*width-joint["ref"])
    angles=np.meshgrid(*centers,indexing="ij")
    qq=head["quat"]
    v=Rotation.from_quat([*qq[1:],qq[0]]).inv().apply(-np.array(head["offset"]))
    root_local=np.broadcast_to(v,(angles[0].size,3)).copy()
    for joint,angle in zip(head["joints"],angles):
        root_local=Rotation.from_rotvec(-angle.reshape(-1,1)*joint["axis"]).apply(root_local)
    unit=.0006
    distinct=np.unique(np.round(root_local/unit).astype(int),axis=0)*unit
    from scipy.spatial.distance import cdist
    farthest=max(cdist(points,hull,"sqeuclidean").max() for points in np.array_split(distinct,max(1,len(distinct)//100)))
    allowance=margin+np.sqrt(3)*unit/2+sum(2*head_pivot*np.sin(w/4) for w in steps)
    upper=min(upper,np.sqrt(farthest)+allowance+max(chain["radii"]))
    return hull,margin,upper,len(grid)


def refine():
    import pandas as pd
    chains=json.loads((OUT/"compiled_chain.json").read_text())
    caches={s:cover(c) for s,c in chains.items()}
    results=json.loads((OUT/"reach.json").read_text())
    for row in results:
        if not row["sampled_subticks"]:continue
        folder=ROOT/row["raw"]
        meta=json.loads((folder/"geometry.json").read_text())
        trace=np.load(OUT/f'{row["seed"]}_{row["arm"]}.npz')
        ticks=trace["subtick"]
        data=np.load(folder/"subtick_geometry.npz")["values"][ticks]
        q=pd.DataFrame(data[:,15:],columns=[j["name"] for j in meta["joints"]])
        lb=[]
        predicted=[]
        yaw_bounds=[]
        for side,chain in chains.items():
            hull,margin,root_upper,n=caches[side]
            ti=meta["tip_ids"].index(meta["geoms"]["walker/labrum_"+side+"_lower_collision"]["id"])
            tip=data[:,3*ti:3*ti+3]
            local=forward(chain,q)
            predicted.append(local)
            # Bound the observed coordinates by rounding into 0.0005 cm bins and adding the bin displacement.
            quant=(local/.0005).round().astype(int)
            keys,ix=np.unique(quant,axis=0,return_inverse=True)
            radius=np.array([np.linalg.norm(hull-k*.0005,axis=1).max() for k in keys])
            motion=radius[ix]+np.linalg.norm(local-quant*.0005,axis=1)+margin
            origin=trace["root_cm"]
            relative=tip[::4]-origin
            radius=np.linalg.norm(relative[:,:2],axis=1)
            horizontal_min=np.full(len(origin),np.inf)
            for theta in np.arange(96)*2*np.pi/96:
                rotated=tip[::4].copy()
                rotated[:,0]=origin[:,0]+radius*np.cos(theta)
                rotated[:,1]=origin[:,1]+radius*np.sin(theta)
                horizontal_min=np.minimum(horizontal_min,capsule_distance(rotated,meta))
            # Every continuous yaw is within half a cell of one circle sample.
            yaw_bounds.append(10*(horizontal_min-2*radius*np.sin(np.pi/192)-max(chain["radii"])-motion[::4]))
            lb.append(10*(capsule_distance(tip,meta)-max(chain["radii"])-motion))
            row["reach"][side].update(grid_centers=n,grid_cover_margin_mm=margin*10,refined_root_upper_mm=root_upper*10)
        error=np.max(np.abs(np.linalg.norm(predicted[0]-predicted[1],axis=1)-np.linalg.norm(data[:,:3]-data[:,3:6],axis=1)))
        assert error<1e-9,error
        fix=np.maximum(trace["fixed_pose_lower_mm"],np.min(lb,axis=0))
        rot=np.maximum(trace["any_heading_lower_mm"],10*(capsule_distance(trace["root_cm"],meta)-max(c[2] for c in caches.values())))
        assert np.all(fix<=data[:,6]*10+1e-6) and np.all(rot<=data[::4,6]*10+1e-6)
        planar=np.maximum(rot,np.min(yaw_bounds,axis=0))
        assert np.all(planar<=data[::4,6]*10+1e-6)
        row.update(yaw_only_lower_mm=float(planar.min()),fixed_refined_min_mm=float(fix.min()),rotation_refined_min_mm=float(rot.min()),tip_pair_fk_error_mm=10*error)
        np.savez_compressed(OUT/f'{row["seed"]}_{row["arm"]}_bounds.npz',subtick=ticks,fixed_mm=fix,control_tick=trace["control_tick"],rotation_mm=rot,yaw_only_mm=planar)
        print(row["seed"],row["arm"],fix.min(),rot.min(),planar.min())
    (OUT/"refined.json").write_text(json.dumps(results,indent=2))

if __name__=="__main__":
    refine()
