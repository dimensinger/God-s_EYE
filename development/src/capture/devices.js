import {zh} from '../core/stored-text.js'
import {cameras} from '../core/cameras.js'
export {remoteCamera} from '../core/cameras.js'
export const cameraType=(label='')=>cameras.identify({label}).impl.source
export const chooseDevices=cameras.choose
export const sourceNames={builtin:zh('source.builtin'),external:zh('source.external'),computer:zh('source.computer'),phone:zh('source.phone'),usb:zh('source.usb')}
export const sourceTags={builtin:zh('source.tag.builtin'),external:'USB',computer:zh('source.tag.computer'),phone:zh('source.tag.phone')}
