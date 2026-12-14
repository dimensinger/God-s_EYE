import {cameras} from '../core/cameras.js'
export {remoteCamera} from '../core/cameras.js'
export const cameraType=(label='')=>cameras.identify({label}).impl.source
export const chooseDevices=cameras.choose
export const sourceNames={builtin:'内置摄像头',external:'USB 外接相机',computer:'电脑相机',phone:'手机 · WebRTC',usb:'USB / 本机'}
export const sourceTags={builtin:'内置',external:'USB',computer:'电脑',phone:'手机'}
