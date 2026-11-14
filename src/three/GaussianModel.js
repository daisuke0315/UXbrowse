// The input coordinate system and Gaussian attributes are not normalized or flipped.
export function validateGaussianPly(bytes) {
  const header = new TextDecoder().decode(new Uint8Array(bytes.buffer ?? bytes, bytes.byteOffset ?? 0,
    Math.min(bytes.byteLength, 65536)));
  const end = header.indexOf('end_header');
  if (!header.startsWith('ply') || end < 0) throw new Error('PLYヘッダーを読み取れません');
  const lines = header.slice(0,end).split(/\r?\n/);
  let inVertex = false, count = 0;
  const fields = new Set();
  for (const line of lines) {
    if (line.startsWith('element ')) {
      const parts = line.trim().split(/\s+/);
      inVertex = parts[1] === 'vertex';
      if (inVertex) count = Number(parts[2]);
    } else if (inVertex && /^property (float|double|float32|float64) /.test(line)) {
      fields.add(line.trim().split(/\s+/).at(-1));
    }
  }
  const required = ['x','y','z','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3',
    'opacity','f_dc_0','f_dc_1','f_dc_2'];
  if (!Number.isSafeInteger(count) || count <= 0 || required.some(field=>!fields.has(field))) {
    throw new Error('3DGS属性（scale・rotation・opacity・SH色）を持つPLYを選択してください。通常の点群/メッシュPLYは非対応です');
  }
  return count;
}

export class GaussianModel {
  static async load(THREE, bytes, fileName) {
    const extension=fileName.toLowerCase().split('.').at(-1);
    if (!['ply','splat','spz'].includes(extension)) throw new Error('PLY・SPLAT・SPZを選択してください');
    if (extension==='ply') validateGaussianPly(bytes);
    const spark=await import('../../vendor/spark/spark.module.js');
    const mesh=new spark.SplatMesh({fileBytes:bytes,fileName,extSplats:true});
    try {
      await mesh.initialized;
      if (!mesh.numSplats) throw new Error('GSにスプラットがありません');
      const bounds=mesh.getBoundingBox(false);
      if (bounds.isEmpty() || ![...bounds.min,...bounds.max].every(Number.isFinite)) {
        throw new Error('GSの座標範囲が不正です');
      }
      return new GaussianModel(THREE,spark,mesh,bounds,fileName);
    } catch (error) {
      mesh.dispose();
      throw error;
    }
  }

  constructor(THREE,spark,mesh,bounds,fileName) {
    this.mesh=mesh;
    this.spark=spark;
    this.object=new THREE.Group();
    this.object.name=fileName;
    this.object.userData={sourceFormat:'3DGS',fileName};
    this.bounds=bounds;
    this.object.add(mesh);
    this.uniforms={
      vsMprEnabled:{value:false},vsMprFrontAlpha:{value:1},vsMprForegroundDistance:{value:0},
      vsMprFadeWidth:{value:10},vsMprFixedFrontSide:{value:0},
      vsMprCenter:{value:new THREE.Vector3()},vsMprNormal:{value:new THREE.Vector3(0,0,1)},
      vsMprU:{value:new THREE.Vector3(1,0,0)},vsMprV:{value:new THREE.Vector3(0,1,0)},
      vsMprEye:{value:new THREE.Vector3()},vsMprHalfSize:{value:new THREE.Vector2(1e20,1e20)},
      vsMprClipToWorld:{value:new THREE.Matrix4()},
    };
  }

  attachVisibility(sparkRenderer) {
    const material=sparkRenderer.material, anchor='vec4 rgba = vRgba;';
    if (!material.fragmentShader.includes(anchor) || !material.fragmentShader.includes('in vec3 vNdc;')) {
      throw new Error('GS表示シェーダーにMPR切断を適用できません');
    }
    const declarations=`
      uniform bool vsMprEnabled;
      uniform float vsMprFrontAlpha;
      uniform float vsMprForegroundDistance;
      uniform float vsMprFadeWidth;
      uniform float vsMprFixedFrontSide;
      uniform vec3 vsMprCenter;
      uniform vec3 vsMprNormal;
      uniform vec3 vsMprU;
      uniform vec3 vsMprV;
      uniform vec3 vsMprEye;
      uniform vec2 vsMprHalfSize;
      uniform mat4 vsMprClipToWorld;
    `;
    // vNdc describes the actual projected Gaussian footprint. Test each pixel,
    // rather than removing a whole Gaussian by its center in the accumulator.
    const clip=`
      if (vsMprEnabled) {
        vec4 pixelWorld = vsMprClipToWorld * vec4(vNdc, 1.0);
        vec3 world = pixelWorld.xyz / pixelWorld.w;
        vec3 ray = world - vsMprEye;
        float denom = dot(ray, vsMprNormal);
        float t = abs(denom)>0.000001 ? dot(vsMprCenter-vsMprEye,vsMprNormal)/denom : -1.0;
        vec3 hit = vsMprEye + ray*t - vsMprCenter;
        float dist = dot(world-vsMprCenter,vsMprNormal);
        float side = abs(vsMprFixedFrontSide)>0.5 ? vsMprFixedFrontSide : (dot(vsMprEye-vsMprCenter,vsMprNormal)<0.0 ? -1.0 : 1.0);
        if(t>0.0 && abs(dot(hit,vsMprU))<=vsMprHalfSize.x && abs(dot(hit,vsMprV))<=vsMprHalfSize.y && dist*side>0.0) {
          float mask = vsMprForegroundDistance<=0.0001 ? 1.0 : 1.0-smoothstep(vsMprForegroundDistance,vsMprForegroundDistance+max(vsMprFadeWidth,0.0001),abs(dist));
          rgba.a *= mix(1.0,vsMprFrontAlpha,mask);
        }
      }
    `;
    Object.assign(material.uniforms,this.uniforms);
    material.fragmentShader=material.fragmentShader.replace('void main() {',declarations+'\nvoid main() {').replace(anchor,anchor+'\n'+clip);
    material.needsUpdate=true;
  }

  syncVisibility(visibility,camera) {
    const u=this.uniforms;
    for (const [key,source] of [['Enabled','enabled'],['FrontAlpha','frontAlpha'],['ForegroundDistance','foregroundDistance'],['FadeWidth','fadeWidth'],['FixedFrontSide','fixedFrontSide']]) {
      u['vsMpr'+key].value=visibility[source];
    }
    for (const [key,source] of [['Center','planeCenter'],['Normal','planeNormal'],['U','planeU'],['V','planeV'],['HalfSize','planeHalfSize']]) {
      u['vsMpr'+key].value.copy(visibility[source]);
    }
    camera.updateMatrixWorld();
    u.vsMprEye.value.setFromMatrixPosition(camera.matrixWorld);
    u.vsMprClipToWorld.value.multiplyMatrices(camera.matrixWorld,camera.projectionMatrixInverse);
    // MPR changes never invalidate the generator or the async sort ordering.
  }

  dispose() { this.mesh.dispose(); }
}
