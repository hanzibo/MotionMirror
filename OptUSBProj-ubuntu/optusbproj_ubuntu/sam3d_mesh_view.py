"""Standalone RGB/mesh viewer. No model, camera, IMU socket or robot imports.

CV camera projection follows SAM 3D Body Studio's overlay_view.py convention.
"""
import ctypes
import json
import queue
import sys
import threading
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets, QtOpenGLWidgets
from OpenGL import GL
from OpenGL.raw.GL.VERSION.GL_1_1 import glGenTextures as raw_gen_textures


def camera_projection(k, width, height, near=.01, far=100.):
    return np.array([[2*k[0,0]/width, 2*k[0,1]/width, 2*k[0,2]/width-1, 0],
                     [0, -2*k[1,1]/height, 1-2*k[1,2]/height, 0],
                     [0, 0, (far+near)/(far-near), -2*far*near/(far-near)],
                     [0, 0, 1, 0]], dtype=np.float32)


def normals(vertices, faces):
    triangles = vertices[faces]
    n = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
    result = np.zeros_like(vertices)
    np.add.at(result, faces.ravel(), np.repeat(n, 3, axis=0))
    result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-20)
    return np.ascontiguousarray(result, dtype=np.float32)


class MeshView(QtOpenGLWidgets.QOpenGLWidget):
    painted = QtCore.Signal(dict)
    failed = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle('SAM 人体网格演示 · 去畸变 RGB · 不控制机器人')
        self.resize(960, 720)
        self.image = self.vertices = self.faces = None
        self.texture = 0
        self.buffers = []
        self.dirty = False
        self.pending_ack = False
        self.last_frame = None

    def load(self, path):
        began = time.monotonic()
        with np.load(path, allow_pickle=False) as d:
            self.image = np.ascontiguousarray(d['rgb'], dtype=np.uint8)
            self.vertices = np.ascontiguousarray(d['vertices'], dtype=np.float32)
            if 'faces' in d:self.faces = np.ascontiguousarray(d['faces'], dtype=np.uint32)
            self.k = d['k'].copy()
            self.opacity = float(d['opacity'])
            self.stamp = int(d['captured_mono_ns'])
        if self.faces is None or self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError('网格数据缺失或形状错误')
        if not np.isfinite(self.vertices).all() or self.faces.max() >= len(self.vertices):
            raise ValueError('网格顶点或索引无效')
        self.normals = normals(self.vertices, self.faces)
        self.load_ms = (time.monotonic()-began)*1000
        self.dirty = self.pending_ack = True
        self.last_frame = time.monotonic()
        self.update()

    def initializeGL(self):
        try:
            ids = np.empty(1, dtype=np.uint32)
            raw_gen_textures(1, ids)
            self.texture = int(ids[0])
            self.buffers = list(map(int, GL.glGenBuffers(3)))
            self.context().aboutToBeDestroyed.connect(self.release)
        except Exception as exc:self.failed.emit(str(exc))

    def paintGL(self):
        began = time.monotonic()
        try:
            GL.glClearColor(.06,.07,.09,1)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            if self.image is None or not self.texture:return
            h,w = self.image.shape[:2]
            dpr = self.devicePixelRatioF()
            ww,hh = int(self.width()*dpr),int(self.height()*dpr)
            scale = min(ww/w,hh/h)
            rw,rh = round(w*scale),round(h*scale)
            GL.glViewport((ww-rw)//2,(hh-rh)//2,rw,rh)
            GL.glMatrixMode(GL.GL_PROJECTION);GL.glLoadIdentity()
            GL.glMatrixMode(GL.GL_MODELVIEW);GL.glLoadIdentity()
            GL.glDisable(GL.GL_DEPTH_TEST);GL.glDisable(GL.GL_LIGHTING)
            GL.glDisable(GL.GL_BLEND);GL.glDisable(GL.GL_CULL_FACE)
            GL.glEnable(GL.GL_TEXTURE_2D);GL.glBindTexture(GL.GL_TEXTURE_2D,self.texture)
            if self.dirty:
                GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT,1)
                GL.glTexImage2D(GL.GL_TEXTURE_2D,0,GL.GL_RGB,w,h,0,GL.GL_RGB,GL.GL_UNSIGNED_BYTE,self.image)
                GL.glTexParameteri(GL.GL_TEXTURE_2D,GL.GL_TEXTURE_MIN_FILTER,GL.GL_LINEAR)
                GL.glTexParameteri(GL.GL_TEXTURE_2D,GL.GL_TEXTURE_MAG_FILTER,GL.GL_LINEAR)
            GL.glColor4f(1,1,1,1);GL.glBegin(GL.GL_QUADS)
            for uv,xy in [((0,1),(-1,-1)),((1,1),(1,-1)),((1,0),(1,1)),((0,0),(-1,1))]:
                GL.glTexCoord2f(*uv);GL.glVertex2f(*xy)
            GL.glEnd();GL.glDisable(GL.GL_TEXTURE_2D)
            vbo,nbo,ebo = self.buffers
            if self.dirty:
                for buffer,values in ((vbo,self.vertices),(nbo,self.normals)):
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER,buffer)
                    GL.glBufferData(GL.GL_ARRAY_BUFFER,values.nbytes,values,GL.GL_STREAM_DRAW)
                # Topology is uploaded only when first seen / changed.
                if getattr(self,'topology',None) is None or not np.array_equal(self.faces,self.topology):
                    GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER,ebo)
                    GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER,self.faces.nbytes,self.faces,GL.GL_STATIC_DRAW)
                    self.topology = self.faces.copy()
                self.dirty = False
            GL.glMatrixMode(GL.GL_PROJECTION)
            GL.glLoadMatrixf(np.ascontiguousarray(camera_projection(self.k,w,h).T))
            GL.glEnable(GL.GL_DEPTH_TEST);GL.glDepthFunc(GL.GL_LESS)
            GL.glEnable(GL.GL_BLEND);GL.glBlendFunc(GL.GL_SRC_ALPHA,GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glEnable(GL.GL_LIGHTING);GL.glEnable(GL.GL_LIGHT0)
            GL.glLightfv(GL.GL_LIGHT0,GL.GL_POSITION,(-.3,-.5,-1.,0.))
            GL.glLightModelfv(GL.GL_LIGHT_MODEL_AMBIENT,(.45,.45,.45,1.))
            GL.glEnable(GL.GL_COLOR_MATERIAL);GL.glEnable(GL.GL_NORMALIZE)
            GL.glColor4f(.4,.8,1.,self.opacity)
            GL.glEnableClientState(GL.GL_VERTEX_ARRAY);GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER,vbo);GL.glVertexPointer(3,GL.GL_FLOAT,0,ctypes.c_void_p(0))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER,nbo);GL.glNormalPointer(GL.GL_FLOAT,0,ctypes.c_void_p(0))
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER,ebo)
            GL.glDrawElements(GL.GL_TRIANGLES,self.faces.size,GL.GL_UNSIGNED_INT,ctypes.c_void_p(0))
            GL.glDisableClientState(GL.GL_VERTEX_ARRAY);GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER,0);GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER,0)
            GL.glDisable(GL.GL_LIGHTING)
            # No glFinish/readback in the live path: paint_ms is CPU submission.
            if self.pending_ack:
                self.pending_ack = False
                self.painted.emit(dict(paint_ms=(time.monotonic()-began)*1000,
                                       load_ms=self.load_ms, captured_mono_ns=self.stamp))
        except Exception as exc:self.failed.emit(str(exc))

    def release(self):
        self.makeCurrent()
        if self.texture:GL.glDeleteTextures(np.array([self.texture],dtype=np.uint32))
        if self.buffers:GL.glDeleteBuffers(len(self.buffers),np.asarray(self.buffers,dtype=np.uint32))
        self.texture = 0;self.buffers = []
        self.doneCurrent()


def main():
    # Request the fixed-function compatibility context used by the viewer only.
    fmt = QtGui.QSurfaceFormat()
    fmt.setVersion(2,1);fmt.setDepthBufferSize(24)
    QtGui.QSurfaceFormat.setDefaultFormat(fmt)
    app = QtWidgets.QApplication([])
    from .ui_theme import apply_studio_theme
    apply_studio_theme(app)
    view = MeshView()
    commands = queue.Queue(maxsize=1)
    def read():
        for line in sys.stdin:
            try:commands.put(json.loads(line),timeout=1)
            except (ValueError,queue.Full):pass
        commands.put(None)
    threading.Thread(target=read,daemon=True).start()
    def emit(value):print(json.dumps(value),flush=True)
    def error(message):emit(dict(error=message));QtCore.QTimer.singleShot(0, app.quit)
    def poll():
        try:command = commands.get_nowait()
        except queue.Empty:
            if view.last_frame is not None and time.monotonic()-view.last_frame>1:
                view.image = None;view.last_frame = None;view.update()
                view.setWindowTitle('SAM 网格观测已过期 · 等待新帧')
            return
        if command is None:app.quit();return
        try:
            view.load(command['path'])
            view.setWindowTitle('SAM 人体网格演示 · 去畸变 RGB · 不控制机器人')
        except Exception as exc:error(str(exc))
    view.painted.connect(emit);view.failed.connect(error)
    timer = QtCore.QTimer();timer.timeout.connect(poll);timer.start(10)
    view.show()
    sys.exit(app.exec())


if __name__ == '__main__':main()
