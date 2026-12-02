import {
  BufferGeometry, CanvasTexture, DynamicDrawUsage, Float32BufferAttribute, GridHelper, Group,
  Line, LineBasicMaterial, Mesh, MeshBasicMaterial, PerspectiveCamera, Points, PointsMaterial, Scene, SphereGeometry,
  SRGBColorSpace, WebGLRenderer,
} from "./vendor/three-0.183.2/three.module.min.js";

let surface;

function sharedSurface() {
  if (surface !== undefined) return surface;
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("webgl2", { alpha: true, antialias: true });
  if (!context) {
    surface = null;
    return surface;
  }
  canvas.dataset.embeddingWebgl = "";
  canvas.setAttribute("aria-hidden", "true");
  const renderer = new WebGLRenderer({ canvas, context, alpha: true, antialias: true });
  const dot = document.createElement("canvas");
  dot.width = dot.height = 32;
  const face = dot.getContext("2d");
  face.fillStyle = "#fff";
  face.beginPath();
  face.arc(16, 16, 14, 0, 2 * Math.PI);
  face.fill();
  surface = { renderer, dotTexture: new CanvasTexture(dot) };
  return surface;
}

function naturalEarthTexture(countries) {
  const atlas = document.createElement("canvas");
  atlas.width = 2048;
  atlas.height = 1024;
  const context = atlas.getContext("2d");
  const projection = d3.geoEquirectangular().scale(atlas.width / (2 * Math.PI))
    .translate([atlas.width / 2, atlas.height / 2]);
  const path = d3.geoPath(projection, context);
  context.fillStyle = "#275878";
  context.fillRect(0, 0, atlas.width, atlas.height);
  context.beginPath();
  path(d3.geoGraticule10());
  context.strokeStyle = "#557b92";
  context.stroke();
  context.beginPath();
  path(countries);
  context.fillStyle = "#52694f";
  context.fill();
  context.strokeStyle = "#93a385";
  context.stroke();
  const texture = new CanvasTexture(atlas);
  texture.colorSpace = SRGBColorSpace;
  return texture;
}

function routeLine(origin, station, color) {
  const interpolate = d3.geoInterpolate(
    [origin.longitude, origin.latitude], [station.longitude, station.latitude],
  );
  const positions = [];
  const lift = Math.min(.22, interpolate.distance * .14);
  const steps = Math.max(6, Math.ceil(interpolate.distance * 24));
  for (let step = 0; step <= steps; step += 1) {
    const progress = step / steps;
    const [longitude, latitude] = interpolate(progress).map((degrees) => degrees * Math.PI / 180);
    const radius = 1.012 + lift * Math.sin(progress * Math.PI);
    const horizontal = radius * Math.cos(latitude);
    positions.push(horizontal * Math.sin(longitude), radius * Math.sin(latitude), horizontal * Math.cos(longitude));
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(positions, 3));
  return new Line(geometry, new LineBasicMaterial({ color, transparent: true, depthWrite: false }));
}

export function createEmbeddingScene(stage, points, clusterColor, pointPosition, countries, origin, routes) {
  const resources = sharedSurface();
  if (!resources) return null;
  const { renderer, dotTexture } = resources;
  const canvas = renderer.domElement;
  stage.prepend(canvas);

  const scene = new Scene();
  const cloud = new Group();
  scene.add(cloud);
  const grid = new GridHelper(2.4, 12, 0x5b807b, 0x253e42);
  grid.position.y = -1;
  grid.material.transparent = true;
  cloud.add(grid);
  const atlas = countries ? naturalEarthTexture(countries) : null;
  const earth = atlas ? new Mesh(
    new SphereGeometry(1, 64, 48), new MeshBasicMaterial({ map: atlas, transparent: true }),
  ) : null;
  if (earth) {
    earth.rotation.y = -Math.PI / 2;
    cloud.add(earth);
  }
  const links = earth ? routes.map(({ station, color }) => {
    const line = routeLine(origin, station, color);
    line.renderOrder = 1;
    cloud.add(line);
    return { station, line };
  }) : [];

  const pointsByCluster = new Map();
  for (const point of points) {
    const members = pointsByCluster.get(point.cluster_id) || [];
    members.push(point);
    pointsByCluster.set(point.cluster_id, members);
  }
  const clusters = new Map();
  for (const [clusterId, members] of pointsByCluster) {
    const geometry = new BufferGeometry();
    const positions = new Float32BufferAttribute(new Float32Array(members.length * 3), 3);
    positions.setUsage(DynamicDrawUsage);
    geometry.setAttribute("position", positions);
    const material = new PointsMaterial({
      color: clusterColor(clusterId),
      size: 4.5,
      sizeAttenuation: false,
      map: dotTexture,
      alphaTest: .45,
    });
    const pointCloud = new Points(geometry, material);
    pointCloud.frustumCulled = false;
    clusters.set(clusterId, pointCloud);
    cloud.add(pointCloud);
  }

  const camera = new PerspectiveCamera(45, 1, .15, 100);
  camera.position.z = 3.4;
  let renderWidth = 0, renderHeight = 0, pixelRatio = 0, previousMix;

  return {
    hasGlobe: Boolean(earth),
    draw({ width, height, centerX, centerY, scale, yaw, pitch, selectedCluster, mix, activeStation }) {
      canvas.hidden = false;
      const resolution = Math.min(window.devicePixelRatio || 1, 2);
      if (width !== renderWidth || height !== renderHeight || resolution !== pixelRatio) {
        renderWidth = width;
        renderHeight = height;
        pixelRatio = resolution;
        renderer.setPixelRatio(resolution);
        renderer.setSize(width, height, false);
      }
      camera.zoom = 2 * scale * camera.position.z * Math.tan(Math.PI / 8) / height;
      camera.setViewOffset(width, height, width / 2 - centerX, height / 2 - centerY, width, height);
      cloud.rotation.set(pitch, yaw, 0);
      grid.material.opacity = mix * .8;
      grid.visible = mix > 0;
      if (earth) {
        earth.visible = mix < 1;
        earth.material.opacity = (1 - mix) ** 2;
        earth.material.depthWrite = mix < .2;
      }
      for (const { station, line } of links) {
        line.visible = mix < .65 && (selectedCluster === null || station.cluster_id === selectedCluster);
        const active = station.station_id === activeStation;
        line.material.opacity = Math.max(0, 1 - mix / .65) * (active ? 1 : .56);
      }
      for (const [clusterId, pointCloud] of clusters) {
        pointCloud.visible = selectedCluster === null || clusterId === selectedCluster;
        if (mix !== previousMix) {
          const positions = pointCloud.geometry.getAttribute("position");
          pointsByCluster.get(clusterId).forEach((point, index) => {
            positions.setXYZ(index, ...pointPosition(point));
          });
          positions.needsUpdate = true;
        }
      }
      previousMix = mix;
      renderer.render(scene, camera);
    },
    hide() {
      canvas.hidden = true;
    },
    dispose() {
      canvas.remove();
      grid.dispose();
      if (earth) {
        earth.geometry.dispose();
        earth.material.dispose();
        atlas.dispose();
      }
      for (const { line } of links) {
        line.geometry.dispose();
        line.material.dispose();
      }
      for (const pointCloud of clusters.values()) {
        pointCloud.geometry.dispose();
        pointCloud.material.dispose();
      }
    },
  };
}
