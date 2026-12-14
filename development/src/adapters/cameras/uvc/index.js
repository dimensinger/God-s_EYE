export default {
  source:'external',
  matches:({label})=>/usb|uvc|brio|logitech|外接|采集卡|capture|cam link|elgato/i.test(label)
}
