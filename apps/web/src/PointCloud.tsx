import { useCopy } from './locale'
import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js'

type GeometryInfo = { objects?: { min: number[]; max: number[] }[]; cameras?: { center: number[] }[] }

export default function PointCloud({ url, info }: { url: string; info?: GeometryInfo }) {
  const t=useCopy()
  const surface = useRef<HTMLDivElement>(null)
  const state = useRef<{ material: THREE.PointsMaterial; axes: THREE.Group; reset: () => void } | null>(null)
  const [status, setStatus] = useState(t('正在加载 PLY…','Loading PLY…'))
  const [size, setSize] = useState(2)
  const [rgb, setRgb] = useState(true)
  const [guides, setGuides] = useState(true)

  useEffect(() => {
    const target = surface.current
    if (!target) return
    let renderer: THREE.WebGLRenderer
    try { renderer = new THREE.WebGLRenderer({ antialias: true }) }
    catch { setStatus(t('此浏览器未启用 WebGL。可下载 PLY 文件。','WebGL is unavailable. Download the PLY file to view it elsewhere.')); return }
    const scene = new THREE.Scene()
    scene.background = new THREE.Color('#17191e')
    const camera = new THREE.PerspectiveCamera(49, 1, 0.001, 100000)
    const controller = new AbortController()
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    target.appendChild(renderer.domElement)
    const axes = new THREE.Group()
    scene.add(axes)
    const material = new THREE.PointsMaterial({ size: 2, sizeAttenuation: false, vertexColors: true, color: '#ffffff' })
    let geometry: THREE.BufferGeometry | null = null
    const resize = () => {
      const width = Math.max(1,target.clientWidth), height = Math.max(1,target.clientHeight)
      camera.aspect = width / height
      camera.updateProjectionMatrix()
      renderer.setSize(width,height)
    }
    const observer = new ResizeObserver(resize)
    observer.observe(target)
    renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene,camera) })
    setStatus(t('正在加载 PLY…','Loading PLY…'))
    fetch(url, { signal: controller.signal }).then(response => {
      if (!response.ok) throw Error(t('无法读取 PLY 文件。','Could not read the PLY file.'))
      return response.arrayBuffer()
    }).then(data => {
      if (controller.signal.aborted) return
      geometry = new PLYLoader().parse(data)
      if (!geometry.getAttribute('position')?.count) throw Error(t('点云为空。','The point cloud is empty.'))
      geometry.computeBoundingSphere()
      const sphere = geometry.boundingSphere!
      const radius = Math.max(sphere.radius,0.01)
      scene.add(new THREE.Points(geometry,material))
      axes.add(new THREE.AxesHelper(radius * .65))
      const grid = new THREE.GridHelper(radius * 3,16,'#696f85','#353942')
      grid.position.set(sphere.center.x,sphere.center.y-radius*.6,sphere.center.z)
      axes.add(grid)
      for (const box of info?.objects ?? []) {
        axes.add(new THREE.Box3Helper(new THREE.Box3(new THREE.Vector3().fromArray(box.min),
          new THREE.Vector3().fromArray(box.max)),new THREE.Color('#f3ac64')))
      }
      for (const view of info?.cameras ?? []) {
        const marker = new THREE.Mesh(new THREE.SphereGeometry(radius*.014,8,6),
          new THREE.MeshBasicMaterial({ color: '#a8b3fc' }))
        marker.position.fromArray(view.center)
        axes.add(marker)
      }
      const reset = () => {
        controls.target.copy(sphere.center)
        const direction = new THREE.Vector3(.28,.20,-1).normalize()
        const distance = radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2))
        camera.position.copy(sphere.center).addScaledVector(direction,distance * 1.06)
        camera.near = radius / 500
        camera.far = radius * 200
        camera.updateProjectionMatrix()
        controls.update()
      }
      state.current = { material,axes,reset }
      reset()
      setStatus('')
    }).catch(error => { if (!controller.signal.aborted) setStatus(error.message || t('无法渲染 PLY。','Could not render the PLY file.')) })
    return () => {
      controller.abort()
      observer.disconnect()
      controls.dispose()
      renderer.setAnimationLoop(null)
      geometry?.dispose()
      material.dispose()
      axes.traverse(node => {
        const entry = node as THREE.Mesh
        entry.geometry?.dispose()
        if (entry.material instanceof THREE.Material) entry.material.dispose()
      })
      renderer.dispose()
      renderer.domElement.remove()
      state.current = null
    }
  }, [url,info,t])

  return <div className="cloud-editor" aria-label={t('三维点云','3D Point Cloud')}>
    <div className="viewer-bar">
      <button onClick={() => state.current?.reset()}>{t('重置视角','Reset view')}</button>
      <label>{t('点大小','Point size')} <input type="range" min="1" max="7" value={size} onChange={event => {
        const value = +event.target.value; setSize(value); if (state.current) state.current.material.size = value
      }}/></label>
      <label><input type="checkbox" checked={rgb} onChange={event => {
        setRgb(event.target.checked)
        if (state.current) { state.current.material.vertexColors = event.target.checked; state.current.material.needsUpdate = true }
      }}/> RGB</label>
      <label><input type="checkbox" checked={guides} onChange={event => {
        setGuides(event.target.checked); if (state.current) state.current.axes.visible = event.target.checked
      }}/> {t('辅助线、框和相机','Guides, boxes and cameras')}</label>
    </div>
    <div className="cloud-surface" ref={surface}/>
    {status && <p role="status" className="cloud-status">{status}</p>}
  </div>
}
