/* Floorplan-aware proposal generation from semantic rooms and building anchors.
 * Door approaches come from the full-width geometry graph, not inferred hinges.
 */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.FloorplanMethod=api;})(typeof globalThis!=="undefined"?globalThis:this,function(){
  "use strict";
  function roomArea(room){const ringArea=ring=>Math.abs(ring.reduce((sum,p,i)=>{const q=ring[(i+1)%ring.length];return sum+p[0]*q[1]-q[0]*p[1];},0))/2;return ringArea(room.polygon)-(room.holes||[]).reduce((sum,h)=>sum+ringArea(h),0);}
  function inside(point,polygon){let value=false;for(let i=0,j=polygon.length-1;i<polygon.length;j=i++)if((polygon[i][1]>point[1])!==(polygon[j][1]>point[1])&&point[0]<(polygon[j][0]-polygon[i][0])*(point[1]-polygon[i][1])/(polygon[j][1]-polygon[i][1])+polygon[i][0])value=!value;return value;}
  function inRoom(point,room){return inside(point,room.polygon)&&!(room.holes||[]).some(hole=>inside(point,hole));}
  function edges(room,ppm){
    const result=[];
    room.polygon.forEach((a,i)=>{
      const b=room.polygon[(i+1)%room.polygon.length],length=Math.hypot(b[0]-a[0],b[1]-a[1]);if(length<ppm*.65)return;
      const tangent=[(b[0]-a[0])/length,(b[1]-a[1])/length],mid=[(a[0]+b[0])/2,(a[1]+b[1])/2];let inward=[-tangent[1],tangent[0]];
      if(!inRoom([mid[0]+inward[0]*ppm*.05,mid[1]+inward[1]*ppm*.05],room))inward=inward.map(v=>-v);
      if(!inRoom([mid[0]+inward[0]*ppm*.05,mid[1]+inward[1]*ppm*.05],room))return;
      result.push({id:i,a,b,length,tangent,inward});
    });return result;
  }
  function analyze(plan,grid,ppm){
    const roomNodes=(plan.rooms||[]).map(room=>({id:room.id,label:room.name||room.id,areaM2:roomArea(room)/ppm**2,wallSegments:edges(room,ppm).length}));
    const connections=[];
    for(const group of grid.terminals?.groups||[])for(const port of group.ports){
      const ids=[...new Set(port.cells.map(id=>grid.roomAt[id]).filter(i=>i>=0))];
      for(const index of ids)connections.push({doorId:port.doorId,roomId:plan.rooms[index].id,component:group.groupId,approachCells:port.cells.length});
    }
    const unique=[...new Map(connections.map(edge=>[[edge.doorId,edge.roomId,edge.component].join(":"),edge])).values()];
    return {method:"Semantic room–Door approach graph, building-anchor proposals and full-width circulation",roomNodes,doorNodes:(plan.doors||[]).map((door,i)=>({id:door.id||"door-"+i,label:"Door "+(i+1),swingReviewed:door.swing?.reviewed===true})),connections:unique,unavailableDoors:grid.terminals?.unavailableDoorCount||0,entryDoorId:plan.entryDoorId||null,entryStatus:plan.entryDoorId?"User-selected reference; review physical entrance":"Deterministic reference only; physical entrance not inferred",scope:"Graph derived from supplied polygons at the measured/assumed scale; geometry errors require user correction."};
  }
  function proposals(item,room,plan,ppm){
    const result=[],side=item.usage?.frontSide||"bottom",frontAngle={bottom:90,top:270,left:180,right:0}[side],boundaries=edges(room,ppm);
    for(const edge of boundaries){
      const desired=(Math.atan2(edge.inward[1],edge.inward[0])*180/Math.PI-frontAngle+360)%360,rotation=item.allowRotation===false?item.rotation||0:desired;
      const angle=rotation*Math.PI/180,c=Math.cos(angle),s=Math.sin(angle);
      const halfNormal=(Math.abs(edge.inward[0]*c+edge.inward[1]*s)*item.widthM+Math.abs(-edge.inward[0]*s+edge.inward[1]*c)*item.depthM)*ppm/2;
      const halfTangent=(Math.abs(edge.tangent[0]*c+edge.tangent[1]*s)*item.widthM+Math.abs(-edge.tangent[0]*s+edge.tangent[1]*c)*item.depthM)*ppm/2;
      if(edge.length<2*halfTangent+ppm*.08)continue;
      const offsets=[.18,.34,.5,.66,.82].map(f=>halfTangent+ppm*.04+f*(edge.length-2*halfTangent-ppm*.08));
      for(const window of plan.windows||[]){const center=window.polygon.reduce((sum,p)=>[sum[0]+p[0]/window.polygon.length,sum[1]+p[1]/window.polygon.length],[0,0]),projection=(center[0]-edge.a[0])*edge.tangent[0]+(center[1]-edge.a[1])*edge.tangent[1],normal=Math.abs((center[0]-edge.a[0])*edge.inward[0]+(center[1]-edge.a[1])*edge.inward[1]);if(normal<ppm*.6&&projection>halfTangent&&projection<edge.length-halfTangent)offsets.push(projection);}
      for(const offset of offsets)result.push({...item,x:edge.a[0]+edge.tangent[0]*offset+edge.inward[0]*(halfNormal+ppm*.04),y:edge.a[1]+edge.tangent[1]*offset+edge.inward[1]*(halfNormal+ppm*.04),rotation,roomId:room.id,placementBasis:`Room ${room.id}, boundary ${edge.id}; back toward wall, front toward room`});
    }
    return result;
  }
  function suitability(item,room){
    if(item.roomId)return 0;
    const label=(room.name||"").toLowerCase(),preferred={bed:["bedroom"],wardrobe:["bedroom","storage"],sofa:["living room"],desk:["bedroom","living room","other room"],table:["kitchen","living room"],chair:["bedroom","living room","kitchen","other room"],bookshelf:["bedroom","living room","storage"]}[item.type]||[];
    return preferred.includes(label)?1:label==="bathroom"||label==="hallway"?-.5:0;
  }
  return {analyze,proposals,suitability,roomArea};
});
